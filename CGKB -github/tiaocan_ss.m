%% 参数设置
%------------------------------------------------------------------------
%% 修改初始化后
%msrcv1:1 1 0.5
%%
clear;
clc;
tic
addpath(genpath(fileparts(mfilename('fullpath'))));
% addpath('E:\MATLAB');
addpath('E:\MATLAB\dataset');
% ====================== 【保存路径设置】======================
load("E:\MATLAB\dataset\yale_3fea.mat");
dataName='yale_res';
savePath = './res/';
if ~exist(savePath,'dir')
    mkdir(savePath);
end

filename = fullfile(savePath, [dataName '.mat']);
% ==========================================================

% 加载数据
% Y=gt;
% Y=truelabel{1}';
% X=data;

% 参数设置
cluster_num = length(unique(Y)); % 类数
viewnum = length(X); % 视图数
N = length(Y); % 样本数目
k = cluster_num;
num_runs = 1; % 实验次数

%超参数
Num=0;
% 注意: L2 归一化后 distX 尺度在 O(1), GLAN 自适应 alpha≈0.4~1, 故参数网格取小值
% 参数尺度依据(针对 NormalizeFea 的 L2 归一化, 列范数 O(1)):
%   alpha : 自表达项 ||H-HZ|| 权重, 参考 0.4~1, 留余量到 5
%   beta  : 张量核范数权重, 软阈值 tau=beta/rho, rho 初始 1e-3, 故取较小值
beta_list=[0.01,0.1,1,5,10];
alpha_list=[0.01,0.1,0.5,1,5];
eta_list=[0.01,0.1,1,5,10];
gamma_list=[0.01,0.1,1,5,10];
% alpha_list=[5];
% beta_list=[1];
% beta_list=[0.0001];
% alpha_list=[0.1];
%阈值
opts = struct();
opts.verbose = false;

% 数据转置 + 标准化(每个样本 L2 归一化, 与参考一致; 原 min-max 会破坏稀疏文本结构)
% 标准化
for i=1:viewnum
    X{i}=normalize(X{i},2,'range',[0,1])';
end

%% 实验及结果分析 + 实时保存
acc_list = [];
ari_list = [];
nmi_list = [];
Result = {}; % 初始化结果元胞数组

for i=1:length(beta_list)
    for j=1:length(alpha_list)
        for kk=1:length(eta_list)
            for ll=1:length(gamma_list)
                    Num=Num+1;%记录轮数
                    beta=beta_list(i);
                    alpha=alpha_list(j);
                    eta=eta_list(kk);
                    gamma=gamma_list(ll);
                   result= MVCGKB(X,alpha,beta,eta,gamma,Y,opts);

acc_list = [acc_list,result(1)];
ari_list = [ari_list,result(2)];
nmi_list = [nmi_list,result(3)];

                    %记录每轮的参数和对应的指标 [alpha, beta, ACC, ARI, NMI]
                    Result{1,Num}=[alpha,beta,acc_list(Num),ari_list(Num),nmi_list(Num)];

                    % ====================== 【核心：每轮实时保存】======================
                    save(filename, 'acc_list','ari_list','nmi_list','Result','Num', '-v7.3');
            end       % =================================================================
        end
    end
end

% 最后再保存一次最终结果
% save(save_file, 'acc_list', 'Result', 'Num', '-v7.3');

% 输出最优结果
kk=3;%输出最大k个准确率对应的参数
[~,index]=maxk(acc_list,kk);%查找最大k个准确率对应的参数
result1=Result{index};
for i=1:size(result1,1)
    result1(i,:)=Result{1,index(i)};
end
disp('最优参数 [alpha, beta, ACC, ARI, NMI]:');
disp(result1);
toc

%% 画图
% plot(lambda3_list,acc_list,'--bo',lambda3_list,ari_list,'--r diamond',lambda3_list,nmi_list,'--gx')
% xlabel('\lambda_{3}')
% ylabel('Performance')
% % grid on
% print('-dpng','-r600','picture\lambda3_fenxi.png')
