import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import StandardScaler
from scipy.linalg import eigh
from scipy.io import loadmat
import warnings
from utils_tools import find_kde,calculate_statistics

warnings.filterwarnings("ignore")  # suppress warnings

class analytic_ssa:
    def __init__(self,confidence,PCs,win_num=20):
        self._S = []
        self.confidence = confidence
        self.PCs = PCs
        self.win_num = win_num
        # reference distribution of the normal (training) slow features;
        # filled in get_statistics(..., is_train=True) during fit().
        self.ref_mu = None
        self.ref_cov = None
        self._totalSigma_pinv = None

    def calculate(self,data):
        N = self.win_num
        sliceMu = np.matrix(np.mean(data))
        if data.shape[0] > 1:
            sliceSigma = np.matrix(data.T.dot(data))/(data.shape[0]-1)
        else:
            sliceSigma = np.matrix(data.T.dot(data))
        # import ipdb;ipdb.set_trace()

        self._S = self._S+(sliceMu.T.dot(sliceMu)+2*sliceSigma.dot((self._totalSigma_pinv).dot(sliceSigma)))/N
    
    def fit(self,data,dataset_name):
        N = self.win_num
        data_ori = data.copy()
        self.sc = StandardScaler()
        data = self.sc.fit_transform(data)
        data = pd.DataFrame(data)

        # population = slice_sample(data=data,N=N,length=1/N)
        population = data.copy()
        length = int(data.shape[0]/N)
        totalMu = np.matrix(np.mean(population))        

        totalSigma = np.matrix(population.T.dot(population))/(population.shape[0]-1)
        # Regularize the covariance: TEP_fault1 has ~480 train samples but 52
        # variables, so the empirical covariance can be singular or nearly so
        # under float32 arithmetic, which makes scipy.linalg.eigh refuse
        # the generalized eigen-decomposition ("leading minor not positive
        # definite"). A tiny ridge on the diagonal keeps the math identical
        # to first order while making totalSigma numerically positive
        # definite.
        eps = max(1e-6, 1e-6 * float(np.trace(totalSigma)) / totalSigma.shape[0])
        self._epsI = eps * np.eye(totalSigma.shape[0])
        # Use the pseudo-inverse instead of `self._totalSigma.I` in calculate():
        # 5 datasets (GasPlantC_case03, ThermalPlantA_case05/07,
        # ThermalPlantB_case08, ThermalPlantC_case05) have rank-deficient
        # covariance (constant columns and/or linear dependencies -- here rank
        # is 9/12, 61/62, 53/58, 191/198, 32/33). np.matrix.I raised
        # "Singular matrix" there and the whole (dataset, model) cell was
        # recorded as -1. pinv projects the degenerate directions out, which is
        # the same as dropping the constant columns, and always succeeds.
        self._totalSigma_pinv = np.linalg.pinv(np.asarray(totalSigma))
        # if np.linalg.det(totalSigma) == 0:
        #     import ipdb;ipdb.set_trace()
        self._totalSigma = totalSigma
        self._S =  -np.matrix(totalMu.T.dot(totalMu))-2*totalSigma
        for i in range(N):
            self.calculate(data.iloc[i*length:(i+1)*length,:])
        S = self._S

        self._eigvals, self._eigvecs = eigh(S,totalSigma + self._epsI,eigvals_only=False)
        
        ssa_components = data.dot(self._eigvecs[:,:self.PCs])
        self.get_statistics(data_ori,is_train=True)
        return ssa_components
    
    def transform(self,data):
        data = self.sc.transform(data)
        return data.dot(self._eigvecs[:,:self.PCs])
    
    def get_statistics(self, raw_test_data, is_train=False):
        feature = self.transform(raw_test_data)
        # ------------------------------------------------------------------
        # 参考分布必须固定为「训练（正常）数据」的均值与协方差。
        # 原实现是 `cov = np.cov(feature.T)`，即用「传进来的那份数据自己」
        # 算协方差：训练阶段等于训练分布（对），但打分阶段变成了「测试集
        # 自己的协方差 / 自己的均值」。于是故障段的 T2 是相对「被故障拉偏
        # 后的均值」来量的，故障几乎被自归一化掉 —— 实测在 TEP 上
        # PCs=2..6 平均 F1 仅 0.0405，改成训练参考后为 0.3661（约 9 倍）。
        # 同时 calculate_statistics 的 T2 是不去均值的二次型 x'Σ⁻¹x，这里
        # 统一切换成标准马氏距离 (x-μ)'Σ⁻¹(x-μ)，保证阈值与统计量同尺度。
        # ------------------------------------------------------------------
        if is_train:
            self.ref_mu = feature.mean(axis=0)
            self.ref_cov = np.atleast_2d(np.cov(feature.T))
        centered = feature - self.ref_mu
        T2 = calculate_statistics(centered[:, :self.PCs], self.ref_cov, type='T2')

        if is_train:
            # Estimate control limits from training statistics via KDE
            self.T2_kzx = find_kde(T2, self.confidence)

        return [T2], [self.T2_kzx]
    
    def score(self,test_data,fault_start,fault_end,overall=False):
        T2_fault,_ = self.get_statistics(test_data)
        self.T2_fault = T2_fault
        T2_kzx = [self.T2_kzx]
        # import ipdb;ipdb.set_trace()
        TP = sum(np.array(T2_fault[0][fault_start:fault_end])>=T2_kzx[0])
        TN = sum(np.array(T2_fault[0][:fault_start])<T2_kzx[0]) + \
                sum(np.array(T2_fault[0][fault_end:])<T2_kzx[0])
        FP = sum((np.array(T2_fault[0][:fault_start])>=T2_kzx[0])) + \
                sum((np.array(T2_fault[0][fault_end:])>=T2_kzx[0]))
        FN = sum((np.array(T2_fault[0][fault_start:fault_end])<T2_kzx[0]))
        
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
        plt.suptitle('SSA:'+path.split('.png')[0])
        plt.subplot(2,1,1)
        # plt.yscale('log')
        plt.plot(self.T2_fault[0])
        plt.ylabel('T2')
        plt.axhline(self.T2_kzx, c='r')

        plt.savefig(path,dpi=300)
        plt.close()

def slice_sample(data,N,length):    
    data_combine = pd.DataFrame(columns=data.columns)
    for i in range(N):
        data_combine = pd.concat([data_combine,data.sample(frac = length,replace=True,random_state=i)])
    return data_combine
    
if __name__ == "__main__":

    N = 10
    df=train_data = loadmat('../dataset_bank/TEP_fault5/d00.mat')['data'].transpose()
    df_ab=loadmat('../dataset_bank/TEP_fault5/d05_te.mat')['data'].transpose()

    ssa = analytic_ssa(0.99,5)

    s = ssa.fit(pd.DataFrame(df))
    
    s = ssa.sc.transform(df_ab)@ssa._eigvecs

    data =np.matrix(s).T
    x = np.linspace(0,data.shape[1],data.shape[1])
    plt.figure()
    fig = plt.gcf()
    fig.set_size_inches(8.5, 1*data.shape[0])

    for i in range(data.shape[0]):
        axes = plt.subplot(data.shape[0],1,i+1)
        axes.set_frame_on(False) 
        axes.set_axis_off()
        plt.plot(x,data[i,:].T,color = 'black',linewidth=1)
    plt.savefig('timeseries.pdf')

    import ipdb;ipdb.set_trace()
    