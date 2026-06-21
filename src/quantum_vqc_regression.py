import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier
from imblearn.over_sampling import SMOTE
from pyvqnet.nn import Module, Parameter
from pyvqnet.tensor import QTensor
from pyvqnet.optim import Adam
from pyvqnet.qnn.vqc.qcircuit import ry, rz, cnot, cz
from pyvqnet.qnn.vqc.qmachine import QMachine
from pyvqnet.qnn.vqc.utils import probs
from pyvqnet.nn.loss import MeanSquaredError
from pyvqnet.tensor import kfloat32, kcomplex64
import pyvqnet
import random
import os

try:
    import matplotlib.pyplot as plt
    PLOTTING_AVAILABLE = True
except ImportError:
    PLOTTING_AVAILABLE = False

# 设置随机种子
def set_seed(seed=2222):
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)

set_seed(2222)

# 变分量子电路层
def variational_layer(qm, weights, wires):
    n_wires = len(wires)
    weight_idx = 0
    for w in wires:
        ry(q_machine=qm, wires=w, params=weights[weight_idx])
        rz(q_machine=qm, wires=w, params=weights[weight_idx + 1])
        weight_idx += 2
    for i in range(n_wires):
        for j in range(i + 1, n_wires):
            cnot(q_machine=qm, wires=[wires[i], wires[j]])
            cz(q_machine=qm, wires=[wires[i], wires[j]])
    return qm

# VQC回归模型
class VQCRegression(Module):
    def __init__(self, num_wires=6, num_layers=5):
        super(VQCRegression, self).__init__()
        self.num_wires = num_wires
        self.num_layers = num_layers
        self.qm = QMachine(num_wires=num_wires, dtype=kcomplex64)
        self.q_weights = Parameter((2 * num_wires, num_layers), dtype=kfloat32)
        self.w = Parameter(shape=[3, 1], dtype=kfloat32)
        self.b = Parameter(shape=[1], dtype=kfloat32)
        init_weights = np.ones((num_wires,), dtype=np.float32) / num_wires
        self.feature_weights = Parameter(shape=(num_wires,), dtype=kfloat32)
        self.feature_weights.data = QTensor(init_weights, dtype=kfloat32)

    def forward(self, input):
        batch_size = input.shape[0]
        self.qm.reset_states(batch_size)
        feature_weights_slice = self.feature_weights.data.numpy()[:input.shape[1]]
        feature_weights_slice = QTensor(feature_weights_slice, dtype=kfloat32)
        data = input * feature_weights_slice
        for i in range(self.num_wires):
            if i < data.shape[1]:
                param = data[:, i]
                ry(q_machine=self.qm, wires=i, params=param)
                rz(q_machine=self.qm, wires=i, params=param)
            else:
                zeros = QTensor(np.zeros(batch_size, dtype=np.float32))
                ry(q_machine=self.qm, wires=i, params=zeros)
                rz(q_machine=self.qm, wires=i, params=zeros)
        wires = list(range(self.num_wires))
        for j in range(self.num_layers):
            variational_layer(self.qm, self.q_weights[:, j], wires)
        probs_out = probs(q_state=self.qm.states, num_wires=self.num_wires, wires=[0, 1, 2])
        features = probs_out[:, :3]
        out = features @ self.w + self.b
        return out.flatten()

# 1. 读取训练数据和测试数据
def load_data(train_path='data/train_preprocessed.csv', test_path='data/test_preprocessed.csv'):
    try:
        train = pd.read_csv(train_path)
        test = pd.read_csv(test_path)
        if train.isnull().any().any() or test.isnull().any().any():
            print("Warning: Missing values detected. Filling with 0.")
            train = train.fillna(0)
            test = test.fillna(0)
    except FileNotFoundError:
        print(f"Error: One of the files not found: {train_path} or {test_path}")
        return None, None
    except pd.errors.EmptyDataError:
        print("Error: One of the CSV files is empty")
        return None, None
    except Exception as e:
        print(f"Error loading files: {e}")
        return None, None
    required_columns = ['charges'] + [col for col in train.columns if col != 'charges']
    if not all(col in train.columns for col in required_columns):
        missing = [col for col in required_columns if col not in train.columns]
        print(f"Error: Missing columns in train dataset: {missing}")
        return None, None
    if 'charges' not in test.columns:
        print("Error: 'charges' column missing in test dataset")
        return None, None
    return train, test

# 2. KMeans自动分箱
def kmeans_binning(train, n_clusters=7, random_state=2222):
    charges_train = train['charges'].values.reshape(-1, 1)
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state)
    charge_class_train = kmeans.fit_predict(charges_train)
    order = np.argsort(kmeans.cluster_centers_.flatten())
    class_map = {old: new for new, old in enumerate(order)}
    charge_class_train = np.vectorize(class_map.get)(charge_class_train)
    train['charge_class'] = charge_class_train
    for i in range(n_clusters):
        count = np.sum(charge_class_train == i)
        print(f"Cluster {i} size: {count}")
        if count < 10:
            print(f"Warning: Cluster {i} has too few samples ({count}) for reliable training")
    return train, kmeans

# 3. 应用SMOTE重采样以平衡簇
def resample_data(train, features, n_clusters=7, random_state=2222):
    X = train[features].values
    y = train['charge_class'].values
    cluster_sizes = [np.sum(y == i) for i in range(n_clusters)]
    min_size = min([s for s in cluster_sizes if s > 0])
    if min_size < 10:
        print(f"Warning: Minimum cluster size ({min_size}) is too small, adjusting SMOTE strategy")
        target_size = max(30, min_size * 2)
    else:
        target_size = max(min_size, 50)
    sampling_strategy = {i: max(target_size, cluster_sizes[i]) for i in range(n_clusters)}
    smote = SMOTE(sampling_strategy=sampling_strategy, random_state=random_state)
    try:
        X_resampled, y_resampled = smote.fit_resample(X, y)
        train_resampled = pd.DataFrame(X_resampled, columns=features)
        train_resampled['charge_class'] = y_resampled
        train_resampled['charges'] = train['charges'].iloc[:len(X)].values
        train_resampled['charges'] = train_resampled['charges'].fillna(train['charges'].mean())
        for i in range(n_clusters):
            count = np.sum(y_resampled == i)
            print(f"Cluster {i} size after resampling: {count}")
        return train_resampled
    except Exception as e:
        print(f"Error in SMOTE resampling: {e}")
        print("Proceeding without resampling")
        return train

# 4. 用特征训练一个分类器
def train_classifier(train, features, max_depth=4, random_state=2222):
    X_cls = train[features].values
    y_cls = train['charge_class'].values
    cls_model = DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)
    cls_model.fit(X_cls, y_cls)
    feature_importances = cls_model.feature_importances_
    print("Feature importances from Decision Tree:", dict(zip(features, feature_importances)))
    return cls_model

# 5. 特征预处理
def preprocess_features(train, test, features, num_wires=6):
    feature_order = ['smoker', 'bmi', 'age', 'children', 'region_northeast', 'region_northwest', 'region_southeast', 'region_southwest', 'sex']
    available_features = [f for f in feature_order if f in train.columns]
    if len(available_features) == len(feature_order):
        X_train = train[feature_order].values
        X_test = test[feature_order].values
    else:
        X_train = train[features].values
        X_test = test[features].values
    scaler_x = MinMaxScaler(feature_range=(0, np.pi))
    X_train = scaler_x.fit_transform(X_train)
    X_test = scaler_x.transform(X_test)
    def pad6(X):
        if X.shape[1] >= 6:
            return X[:, :6]
        X_pad = np.zeros((X.shape[0], 6))
        X_pad[:, :X.shape[1]] = X
        return X_pad
    X_train = pad6(X_train)
    X_test = pad6(X_test)
    return X_train, X_test, scaler_x

# 6. 针对训练集每个区间训练VQC回归模型
def train_regression_models(train, X_train, n_clusters=7, epochs=300, lr=0.01):
    train['charges_log'] = np.log1p(train['charges'])
    scalers_y = []
    models = []
    history = {f'cluster_{i}': {'train_loss': [], 'val_loss': [], 'train_rmse': [], 'val_rmse': [], 'train_r2': []}
               for i in range(n_clusters)}
    train_preds_std = []
    val_preds_std = []
    train_origs = []
    val_origs = []
    train_indices = []
    val_indices = []

    for i in range(n_clusters):
        print(f"\nTraining VQC model for cluster {i+1}/{n_clusters}")
        group = train[train['charge_class'] == i]
        if len(group) < 10:
            print(f"Error: Cluster {i+1} has too few samples ({len(group)}), skipping training")
            models.append(None)
            scalers_y.append(None)
            train_preds_std.append(np.array([]))
            val_preds_std.append(np.array([]))
            train_origs.append(np.array([]))
            val_origs.append(np.array([]))
            train_indices.append(np.array([]))
            val_indices.append(np.array([]))
            continue

        X_group = X_train[group.index]
        y_group = group['charges_log'].values
        scaler_y = StandardScaler()
        y_group_std = scaler_y.fit_transform(y_group.reshape(-1, 1)).flatten()
        scalers_y.append(scaler_y)

        X_tr, X_val, y_tr, y_val, idx_tr, idx_val = train_test_split(
            X_group, y_group_std, group.index, test_size=0.2, random_state=2222
        )

        X_tr_t = QTensor(X_tr.astype(np.float32), dtype=kfloat32)
        X_val_t = QTensor(X_val.astype(np.float32), dtype=kfloat32)
        y_tr_t = QTensor(y_tr.reshape(-1, 1), dtype=kfloat32)
        y_val_t = QTensor(y_val.reshape(-1, 1), dtype=kfloat32)

        model = VQCRegression(num_wires=6, num_layers=5)
        opt = Adam(model.parameters(), lr=lr)
        best_val_rmse = float('inf')
        patience = 50
        counter = 0

        for epoch in range(epochs):
            model.train()
            opt.zero_grad()
            pred = model(X_tr_t)
            if pred.shape != y_tr_t.shape:
                pred = pred.reshape(y_tr_t.shape)
            loss = MeanSquaredError()(y_tr_t, pred)
            loss.backward()
            opt.step()

            with pyvqnet.no_grad():
                model.eval()
                tr_pred = model(X_tr_t).numpy().flatten()
                val_pred = model(X_val_t).numpy().flatten()

            tr_rmse = np.sqrt(np.mean((tr_pred - y_tr) ** 2))
            val_rmse = np.sqrt(np.mean((val_pred - y_val) ** 2))
            tr_loss = loss.item()
            val_loss = MeanSquaredError()(QTensor(val_pred.reshape(-1, 1)), y_val_t).item()

            def r2(y, yhat):
                ss_res = np.sum((y - yhat) ** 2)
                ss_tot = np.sum((y - np.mean(y)) ** 2)
                return 1 - (ss_res / ss_tot) if ss_tot > 1e-10 else 0.0

            tr_r2 = r2(y_tr, tr_pred)

            history[f'cluster_{i}']['train_loss'].append(tr_loss)
            history[f'cluster_{i}']['val_loss'].append(val_loss)
            history[f'cluster_{i}']['train_rmse'].append(tr_rmse)
            history[f'cluster_{i}']['val_rmse'].append(val_rmse)
            history[f'cluster_{i}']['train_r2'].append(tr_r2)

            if val_rmse < best_val_rmse:
                best_val_rmse = val_rmse
                counter = 0
            else:
                counter += 1
            if counter >= patience:
                print(f"Early stopping at epoch {epoch + 1} for cluster {i+1}")
                break

            if (epoch + 1) % 10 == 0:
                print(f"Cluster {i+1}, Epoch [{epoch + 1}/{epochs}], "
                      f"Train Loss: {tr_loss:.4f}, Val Loss: {val_loss:.4f}, "
                      f"Train RMSE: {tr_rmse:.4f}, Val RMSE: {val_rmse:.4f}, "
                      f"Train R2: {tr_r2:.4f}")

        models.append(model)
        with pyvqnet.no_grad():
            model.eval()
            train_preds_std.append(model(X_tr_t).numpy().flatten())
            val_preds_std.append(model(X_val_t).numpy().flatten())
        train_origs.append(train.loc[idx_tr, 'charges'].values)
        val_origs.append(train.loc[idx_val, 'charges'].values)
        train_indices.append(idx_tr)
        val_indices.append(idx_val)

    train_pred_std = np.concatenate(train_preds_std)
    val_pred_std = np.concatenate(val_preds_std)
    y_train_orig = np.concatenate(train_origs)
    y_val_orig = np.concatenate(val_origs)
    train_idx = np.concatenate(train_indices)
    val_idx = np.concatenate(val_indices)

    train_order = np.argsort(train_idx)
    val_order = np.argsort(val_idx)
    train_pred_std = train_pred_std[train_order]
    val_pred_std = val_pred_std[val_order]
    y_train_orig = y_train_orig[train_order]
    y_val_orig = y_val_orig[val_order]

    train_pred_log = np.zeros_like(train_pred_std)
    val_pred_log = np.zeros_like(val_pred_std)
    offset = 0
    val_offset = 0
    for i in range(n_clusters):
        if scalers_y[i] is None:
            continue
        train_len = len(train_indices[i])
        val_len = len(val_indices[i])
        if train_len > 0:
            train_pred_log[offset:offset + train_len] = scalers_y[i].inverse_transform(
                train_pred_std[offset:offset + train_len].reshape(-1, 1)).flatten()
        if val_len > 0:
            val_pred_log[val_offset:val_offset + val_len] = scalers_y[i].inverse_transform(
                val_pred_std[val_offset:val_offset + val_len].reshape(-1, 1)).flatten()
        offset += train_len
        val_offset += val_len

    train_pred = np.expm1(train_pred_log)
    val_pred = np.expm1(val_pred_log)
    return models, scalers_y, train_pred, val_pred, y_train_orig, y_val_orig, history

# 7. 测试集分七组并预测
def predict_test(X_test, test, cls_model, models, scalers_y, features, n_clusters=7):
    test_class_pred = cls_model.predict(test[features].values)
    test_indices = [np.where(test_class_pred == i)[0] for i in range(n_clusters)]
    X_test_t = QTensor(X_test.astype(np.float32), dtype=kfloat32)
    test_pred = np.zeros(X_test.shape[0])

    with pyvqnet.no_grad():
        for i, (idx, model, scaler) in enumerate(zip(test_indices, models, scalers_y)):
            if model is None or scaler is None or len(idx) == 0:
                print(f"Warning: No prediction for cluster {i} (empty or skipped)")
                continue
            idx_tensor = QTensor(idx.astype(np.int32), dtype=kfloat32)
            X_subset = X_test_t[idx_tensor]
            if X_subset.shape[0] > 0:
                pred_std = model(X_subset).numpy().flatten()
                pred_log = scaler.inverse_transform(pred_std.reshape(-1, 1)).flatten()
                test_pred[idx] = np.expm1(pred_log)

    return test_pred, test_class_pred

# 8. 计算评估指标
def compute_metrics(y_true, y_pred):
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (np.sum((y_true - y_pred) ** 2) / ss_tot) if ss_tot > 1e-10 else 0.0
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    return r2, mae, rmse

# 9. 输出和可视化结果
def output_results(train_pred, val_pred, test_pred, y_train_orig, y_val_orig, y_test_orig, history,
                   output_dir='preprocessed'):
    train_r2, train_mae, train_rmse = compute_metrics(y_train_orig, train_pred)
    val_r2, val_mae, val_rmse = compute_metrics(y_val_orig, val_pred)
    test_r2, test_mae, test_rmse = compute_metrics(y_test_orig, test_pred)

    print('\n训练集预测精度指标如下:')
    print(f'训练集数据的R2为: {train_r2:.4f}')
    print(f'训练集数据的MAE为: {train_mae:.4f}')
    print(f'训练集数据的RMSE为: {train_rmse:.4f}\n')

    print('验证集预测精度指标如下:')
    print(f'验证集数据的R2为: {val_r2:.4f}')
    print(f'验证集数据的MAE为: {val_mae:.4f}')
    print(f'验证集数据的RMSE为: {val_rmse:.4f}\n')

    print('测试集预测精度指标如下:')
    print(f'测试集数据的R2为: {test_r2:.4f}')
    print(f'测试集数据的MAE为: {test_mae:.4f}')
    print(f'测试集数据的RMSE为: {test_rmse:.4f}')

    os.makedirs(output_dir, exist_ok=True)
    np.savetxt(os.path.join(output_dir, 'test_predictions.txt'), test_pred, fmt='%.4f')

    if PLOTTING_AVAILABLE:
        try:
            plt.figure(figsize=(18, 12))
            for i, key in enumerate(history.keys()):
                plt.subplot(3, 2, 1)
                plt.plot(history[key]['train_loss'], label=f'Train Loss Cluster {i+1}')
                plt.plot(history[key]['val_loss'], label=f'Val Loss Cluster {i+1}')
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.title('Training and Validation Loss')
                plt.legend()

                plt.subplot(3, 2, 2)
                plt.plot(history[key]['train_rmse'], label=f'Train RMSE Cluster {i+1}')
                plt.plot(history[key]['val_rmse'], label=f'Val RMSE Cluster {i+1}')
                plt.xlabel('Epoch')
                plt.ylabel('RMSE')
                plt.title('Training and Validation RMSE')
                plt.legend()

            plt.subplot(3, 2, 3)
            plt.scatter(y_train_orig, train_pred, alpha=0.5)
            plt.plot([min(y_train_orig), max(y_train_orig)],
                     [min(y_train_orig), max(y_train_orig)], 'r--')
            plt.xlabel('True Values')
            plt.ylabel('Predictions')
            plt.title(f'Training Set: True vs Predicted (R²={train_r2:.4f})')

            plt.subplot(3, 2, 4)
            plt.scatter(y_val_orig, val_pred, alpha=0.5)
            plt.plot([min(y_val_orig), max(y_val_orig)],
                     [min(y_val_orig), max(y_val_orig)], 'r--')
            plt.xlabel('True Values')
            plt.ylabel('Predictions')
            plt.title(f'Validation Set: True vs Predicted (R²={val_r2:.4f})')

            plt.subplot(3, 2, 5)
            plt.scatter(y_test_orig, test_pred, alpha=0.5)
            plt.plot([min(y_test_orig), max(y_test_orig)],
                     [min(y_test_orig), max(y_test_orig)], 'r--')
            plt.xlabel('True Values')
            plt.ylabel('Predictions')
            plt.title(f'Test Set: True vs Predicted (R²={test_r2:.4f})')

            plt.subplot(3, 2, 6)
            plt.hist(y_test_orig, bins=30, alpha=0.5, label='True Values')
            plt.hist(test_pred, bins=30, alpha=0.5, label='Predictions')
            plt.xlabel('Value')
            plt.ylabel('Frequency')
            plt.title('Test Set: True Values vs Predictions Distribution')
            plt.legend()

            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'vqc_regression_results.png'))
            pass  # plt.show() disabled (headless)
        except Exception as e:
            print(f"Error in visualization: {e}")
            print("Skipping visualization due to error.")
    else:
        print("matplotlib not available, skipping visualization.")

# 10. 主流程
def main():
    train_path = 'data/train_preprocessed.csv'
    test_path = 'data/test_preprocessed.csv'
    num_wires = 6
    n_clusters = 7
    random_state = 2222
    epochs = 200
    lr = 0.2

    train, test = load_data(train_path, test_path)
    if train is None or test is None:
        return

    features = [col for col in train.columns if col not in ['charges', 'charge_class']]
    train, kmeans = kmeans_binning(train, n_clusters, random_state)
    train = resample_data(train, features, n_clusters, random_state)
    cls_model = train_classifier(train, features, max_depth=4, random_state=random_state)
    X_train, X_test, scaler_x = preprocess_features(train, test, features, num_wires)
    models, scalers_y, train_pred, val_pred, y_train_orig, y_val_orig, history = train_regression_models(
        train, X_train, n_clusters, epochs, lr
    )
    test_pred, test_class_pred = predict_test(X_test, test, cls_model, models, scalers_y, features, n_clusters)
    y_test_orig = test['charges'].values
    output_results(train_pred, val_pred, test_pred, y_train_orig, y_val_orig, y_test_orig, history)

if __name__ == "__main__":
    main()