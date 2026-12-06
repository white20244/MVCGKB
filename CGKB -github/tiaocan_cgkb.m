%% MVCGKB 两阶段调参
%   第一阶段: 用 MVCGKB_1stage 网格搜索 alpha/beta 的最优值
%   第二阶段: 将第一阶段最优的 alpha/beta 输入 MVCGKB, 固定不变, 网格搜索 eta/gamma
%   最终得到四个参数的最优值 [alpha, beta, eta, gamma]
%%
clear;
clc;
tic
addpath(genpath(fileparts(mfilename('fullpath'))));
% addpath('E:\MATLAB');
addpath('E:\MATLAB\dataset');
% ====================== 【保存路径设置】======================
load("E:\MATLAB\dataset\prokaryotic.mat");
dataName='prokaryotic_res';
savePath = './res/';
if ~exist(savePath,'dir')
    mkdir(savePath);
end

filename = fullfile(savePath, [dataName '.mat']);
% ==========================================================

% 参数设置
cluster_num = length(unique(Y)); % 类数
viewnum = length(X); % 视图数
N = length(Y); % 样本数目
k = cluster_num;

% 指标列索引(在 result 中): ACC=1, ARI=2, NMI=3
% 以该指标作为"最优"的评判准则(默认 ACC, 可改为 3 用 NMI)
sel_idx = 1;

% 阈值
opts = struct();
opts.verbose = false;

% 数据转置 + 标准化(每个样本 L2 归一化)
for i=1:viewnum
    X{i}=normalize(X{i},2,'range',[0,1])';
end

%% ====================== 参数网格 ======================
% 第一阶段(MVCGKB_1stage): alpha, beta
% 参数尺度依据(针对 NormalizeFea 的 L2 归一化, 列范数 O(1)):
%   alpha : 自表达项 ||H-HZ|| 权重, 参考 0.4~1, 留余量到 5
%   beta  : 张量核范数权重, 软阈值 tau=beta/rho, rho 初始 1e-3, 故取较小值
alpha_list=[0.01,0.1,0.5,1,5];
beta_list=[0.1,1,5,10,15,20];

% 第二阶段(MVCGKB): eta, gamma
% 依据 k-block 子问题: C = (2A + eta*F*F')/(2*(1+gamma))
%   A 为 sinkhorn 后的双随机矩阵(元素量级 ~1/n), F*F' 元素量级 ~k/n
%   eta 控制 k-block 结构强度, gamma 控制 S 的平滑(越大 S 越软)
%   demo 中参考值 eta=1, gamma=0.1 (prokaryotic, Table 2)
eta_list=[0.01,0.1,1,5,10];
gamma_list=[0.01,0.1,1,5,10];

%% ====================== 第一阶段: 调 alpha/beta ======================
fprintf('========== 第一阶段: MVCGKB_1stage 调 alpha/beta ==========\n');
N1 = length(beta_list)*length(alpha_list);
Result1 = cell(1, N1);   % 每行 [alpha, beta, ACC, ARI, NMI]
score1  = zeros(1, N1);  % 用于挑选最优的指标值
Num1 = 0;

for i=1:length(beta_list)
    for kk=1:length(alpha_list)
        Num1=Num1+1;%记录轮数
        beta=beta_list(i);
        alpha=alpha_list(kk);
        [result,~] = MVCGKB_1stage(X,alpha,beta,Y,opts);

        Result1{Num1} = [alpha,beta,result(1),result(2),result(3)];
        score1(Num1)  = result(sel_idx);

        % ====================== 【核心：每轮实时保存】======================
        save(filename, 'Result1','score1','Num1','-v7.3');
        % =================================================================
    end
end

% 输出第一阶段最优结果
[~,best_idx1] = max(score1);
best1 = Result1{best_idx1};
alpha_opt = best1(1);
beta_opt = best1(2);

kk_top=3;%输出最大 k 个指标对应的参数
[~,index1]=maxk(score1,kk_top);
top1 = zeros(kk_top, size(Result1{1},2));
for i=1:kk_top
    top1(i,:)=Result1{index1(i)};
end
disp('第一阶段最优参数 [alpha, beta, ACC, ARI, NMI]:');
disp(top1);
fprintf('>>> 选定并固定: alpha=%.4g, beta=%.4g\n\n', alpha_opt, beta_opt);

%% ====================== 第二阶段: 调 eta/gamma ======================
fprintf('========== 第二阶段: MVCGKB 调 eta/gamma ==========\n');
N2 = length(eta_list)*length(gamma_list);
Result2 = cell(1, N2);   % 每行 [alpha, beta, eta, gamma, ACC, ARI, NMI]
score2  = zeros(1, N2);
Num2 = 0;

for i=1:length(eta_list)
    for j=1:length(gamma_list)
        Num2=Num2+1;%记录轮数
        eta=eta_list(i);
        gamma=gamma_list(j);
        [result, ~] = MVCGKB(X,alpha_opt,beta_opt,eta,gamma,Y,opts);
        Result2{Num2} = [alpha_opt,beta_opt,eta,gamma, ...
                         result(1),result(2),result(3)];
        score2(Num2)  = result(sel_idx);

        % ====================== 【核心：每轮实时保存】======================
        save(filename, 'Result2','score2','Num2','-v7.3');
        % =================================================================
    end
end

% 输出第二阶段最优结果
[~,best_idx2] = max(score2);
best2 = Result2{best_idx2};
eta_opt = best2(3);
gamma_opt = best2(4);

[~,index2]=maxk(score2,kk_top);
top2 = zeros(kk_top, size(Result2{1},2));
for i=1:kk_top
    top2(i,:)=Result2{index2(i)};
end
disp('第二阶段最优参数 [alpha, beta, eta, gamma, ACC, ARI, NMI]:');
disp(top2);

%% ====================== 最终结果 ======================
final_opt = [alpha_opt, beta_opt, eta_opt, gamma_opt, ...
             best2(5), best2(6), best2(7)];
fprintf('\n========== 最终四个参数最优值 ==========\n');
fprintf('alpha  = %.4g\n', alpha_opt);
fprintf('beta   = %.4g\n', beta_opt);
fprintf('eta    = %.4g\n', eta_opt);
fprintf('gamma  = %.4g\n', gamma_opt);
fprintf('对应指标: ACC=%.4f, ARI=%.4f, NMI=%.4f\n', ...
    best2(5), best2(6), best2(7));

% 最终保存
save(filename, 'Result1','score1','Result2','score2','final_opt','-v7.3');
toc

%% 画图(可选): eta/gamma 对性能的影响
% 此处仅演示二维网格热图的思路, 按需取消注释
% score2_mat = reshape(score2, length(gamma_list), length(eta_list));
% figure; imagesc(eta_list, gamma_list, score2_mat); colorbar;
% set(gca,'YDir','normal');
% xlabel('\eta'); ylabel('\gamma'); title('ACC vs (\eta,\gamma)');
