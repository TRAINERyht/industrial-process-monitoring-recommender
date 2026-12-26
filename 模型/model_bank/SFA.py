# from scipy.linalg import expm
import scipy.linalg
# import scipy.stats as stats
import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns
# from matplotlib.font_manager import FontProperties
# import math
# from scipy import stats
from utils_tools import find_kde, calculate_statistics
import matplotlib.pyplot as plt
# plt.rcParams['font.sans-serif']=['simhei']
plt.rcParams['font.sans-serif']=['Microsoft YaHei']
plt.rcParams['axes.unicode_minus']=False

class SFA:
    """
    Slow Feature Analysis (SFA).
    """
    def __init__(self,confidence,PCs):  # requires prior normalization
        self.confidence = confidence
        self.sf_num = PCs

        self.EB = None
        self.EZ = None
        self.Diff_Data = None
        self.W = None
        self.eig_values = None
        self.org_data = None

        self.Td_kzx = None
        self.Te_kzx = None
        self.Sd_kzx = None
        self.Se_kzx = None

    def get_EB(self, data):
        """
        Covariance matrix of raw data.
        :param data: raw data, shape samples x variables
        """
        return np.cov(data.T)

    def get_ZB(self, diff_data):
        """
        Covariance matrix of first-order differences.
        :param diff_data: differenced data, shape samples x variables
        """
        return np.cov(diff_data.T)

    def get_diff_data(self, data, axis=0):
        """ 
        First-order difference along axis (default: samples).
        :param data: raw data, shape samples x variables
        :param axis: difference axis, usually 0
        :return: differenced data, shape samples x variables
        """
        diff1 = np.diff(data, axis=axis)
        diff2 = data[0, :] - data[-1, :]
        diff = np.concatenate((diff2[np.newaxis,:], diff1), axis=0)
        return np.array(diff,dtype='float32')

    def decide_slow_or_fast(self, data, feature):
        """Determine the number of slow features.
        Input:
         data (samples x variables): raw data.
         feature: slow features from SFA.
        Output:
         sf_num: number of slow features."""
        data_diff = self.get_diff_data(data, 0)
        delta_data_criterion = np.diag(data_diff.T@data_diff)/np.diag(data.T@data)
        index = int(np.floor(np.size(data,1)*0.9))
        slow_fast_criterion = np.sort(delta_data_criterion)
        slow_fast_criterion = slow_fast_criterion[index]
        T = feature
        S = self.get_diff_data(T, 0)
        feature_value = np.diag(S.T@S)/np.diag(T.T@T)
        # 修正：判据可能把所有特征都划成 slow（sf_num == 维度），
        # 后面 feature[:, sf_num:] 就是空数组，Te 统计量算不出来、直接 IndexError。
        # 至少留一个 fast 特征、也至少留一个 slow 特征。
        d = int(np.shape(feature)[1])
        self.sf_num = int(np.clip(sum(feature_value - slow_fast_criterion <= 0), 1, max(1, d - 1)))
        return self.sf_num

    def fit(self, data_original,dataset_name):
        """
        Fit SFA on training data.
        :param data_original: training data, shape samples x variables
        :return: sorted eigenvalues; number of slow features
        """
        raw_data = data_original.copy()
        self.data_mean = np.mean(data_original,0)
        self.data_std = np.std(data_original,0)
        # 常数列（std=0）会让标准化除零 -> NaN -> scipy.linalg.eig 直接抛
        # "array must not contain infs or NaNs"（ThermalPlantA_case07 等案例）。
        # std 小于 1e-12 时按 1.0 处理：非常数列的数值完全不变。
        self.data_std = np.where(self.data_std < 1e-12, 1.0, self.data_std)
        data_original = (data_original - self.data_mean)/(self.data_std)

        # Keep these as locals: storing the full (normalized) training set and
        # its first-order differences on self meant every one of the ~50 model
        # configs retained a full copy of the training data in RAM.
        org_data = data_original
        self.EB = self.get_EB(org_data)
        diff_data = self.get_diff_data(org_data, axis=0)
        self.EZ = self.get_ZB(diff_data)
        # 兜底①：清洗协方差里的非有限值（秩亏时 np.cov 会出 NaN）。
        # 数值本来就有限时是恒等操作，不影响其它案例。
        self.EB = np.nan_to_num(self.EB, nan=0.0, posinf=0.0, neginf=0.0)
        self.EZ = np.nan_to_num(self.EZ, nan=0.0, posinf=0.0, neginf=0.0)
        # 兜底②：常数列/完全共线会让 EB 奇异，广义特征分解给出发散结果。
        # 仅在真正秩亏时加岭正则（相对量级 1e-8），良态案例完全不改。
        _d = self.EB.shape[0]
        try:
            _rank_def = np.linalg.matrix_rank(self.EB) < _d
        except Exception:
            _rank_def = True
        if _rank_def:
            _tr = float(np.real(np.trace(self.EB)))
            _reg = 1e-8 * (_tr / _d if _tr > 0 else 1.0)
            self.EB = self.EB + _reg * np.eye(_d)
        eig_values, eig_vector = scipy.linalg.eig(self.EZ, self.EB)
        sorted_indices = np.argsort(eig_values)
        self.W = eig_vector[:, sorted_indices]
        _sc = np.std(org_data @ self.W, axis=0)
        _sc = np.where(np.abs(_sc) < 1e-12, 1.0, _sc)
        self.W = self.W / _sc
        feature = data_original@self.W
        # self.decide_slow_or_fast(data_original, feature)
        # self.sf_num
        self.eig_values = eig_values[sorted_indices]
        self.get_statistics(raw_data,is_train=True)  # control limits from training data
        return self.eig_values, self.sf_num


    def transform(self, data_original):
        """
        Project data to slow features.
        :param data_original: raw data, shape samples x variables
        :return: slow features, shape samples x features
        """
        data_nor = (data_original - self.data_mean)/(self.data_std)
        feature = data_nor@self.W
        return feature
    
    def _limit(self, stat):
        """把 KDE 控制限包一层，处理两种退化情形。

        1) 统计量在训练段上几乎无变化（例如 slow/fast 划分后某一侧子空间近似为零），
           seaborn 的 KDE 拟合会失败（ax.lines 为空）→ 原来的实现直接 IndexError。
        2) 统计量本身是常数时，KDE 同样不可用。

        第 2 种情形不能退化成「阈值取常数」：SPE 的比较是 `>=`，常数阈值会让所有点都报警。
        这种统计量没有任何分辨力，阈值设为 +inf（永不报警），让另一路统计量单独工作，
        比把所有样本都标成异常要诚实得多。
        """
        s = np.asarray(stat, dtype=float).ravel()
        s = s[np.isfinite(s)]
        if s.size == 0:
            return np.inf
        if np.ptp(s) < 1e-12:
            return np.inf
        try:
            return find_kde(s, self.confidence)
        except Exception:
            return float(np.quantile(s, self.confidence))

    def get_statistics(self, raw_test_data, is_train=False):
        """
        Compute monitoring statistics.
        Input feature: extracted features, shape samples x features
        Input cov: covariance matrix (required for test, optional for train)
        Output statistics: list of statistic vectors, each shape samples x 1
        Output kzx: control limits, shape 2 x 1
        """
        data_nor = (raw_test_data - self.data_mean)/(self.data_std)
        feature = data_nor@self.W
        Td = calculate_statistics(feature[:, :self.sf_num], type='SPE')
        Te = calculate_statistics(feature[:, self.sf_num:], type='SPE')

        # diff_feature = self.get_diff_data(feature)
        # cov_diff_feature = np.cov(diff_feature.T)
        # Sd = calculate_statistics(diff_feature[:, :self.sf_num], cov=cov_diff_feature[:self.sf_num,:self.sf_num], type='T2')
        # Se = calculate_statistics(diff_feature[:, self.sf_num:], cov=cov_diff_feature[self.sf_num:,self.sf_num:], type='T2')
        if is_train:
            # Estimate control limits from training statistics via KDE
            self.Td_kzx = self._limit(Td)
            self.Te_kzx = self._limit(Te)
            # self.Sd_kzx = find_kde(Sd, confidence)
            # self.Se_kzx = find_kde(Se, confidence)
        # return [Td, Te, Sd, Se], [self.Td_kzx, self.Te_kzx, self.Sd_kzx, self.Se_kzx]
        return [Td, Te], [self.Td_kzx, self.Te_kzx]

    def score(self,test_data,fault_start,fault_end,overall=False):
        T2_fault, _ = self.get_statistics(test_data)
        T2_kzx = [self.Td_kzx, self.Te_kzx]
        self.T2_fault = T2_fault
        TP = sum((np.array(T2_fault[0][fault_start:fault_end])>=T2_kzx[0])|(np.array(T2_fault[1][fault_start:fault_end])>=T2_kzx[1]))
        TN = sum((np.array(T2_fault[0][:fault_start])<T2_kzx[0])&(np.array(T2_fault[1][:fault_start])<T2_kzx[1])) + \
                sum((np.array(T2_fault[0][fault_end:])<T2_kzx[0])&(np.array(T2_fault[1][fault_end:])<T2_kzx[1]))
        FP = sum((np.array(T2_fault[0][:fault_start])>=T2_kzx[0])|(np.array(T2_fault[1][:fault_start])>=T2_kzx[1])) + \
                sum((np.array(T2_fault[0][fault_end:])>=T2_kzx[0])|(np.array(T2_fault[1][fault_end:])>=T2_kzx[1]))
        FN = sum((np.array(T2_fault[0][fault_start:fault_end])<T2_kzx[0])&(np.array(T2_fault[1][fault_start:fault_end])<T2_kzx[1]))
        
        # Accuracy: fraction of correctly classified samples
        if overall:
            # Precision= TP / TP + FP
            # Recall = TP / TP + FN
            # F1 = 2 P * R / P + R
            Pre = TP/(TP+FP)
            Rec = TP/(TP+FN)
            return  2*Pre*Rec/(Pre+Rec)
        else:
            return TP/(fault_end-fault_start)
    
    def plot(self,path):
        plt.suptitle('SFA:'+path.split('.png')[0])
        plt.subplot(2,1,1)
        # plt.yscale('log')
        plt.plot(self.T2_fault[0])
        plt.ylabel('Td_test')
        plt.axhline(self.Td_kzx, c='r')
        plt.subplot(2,1,2)
        # plt.yscale('log')
        plt.plot(self.T2_fault[1])
        plt.ylabel('Te_test')
        plt.axhline(self.Te_kzx, c='r')
        plt.savefig(path,dpi=300)
        plt.close()
