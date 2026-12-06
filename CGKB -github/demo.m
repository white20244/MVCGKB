%% 参数设置
%------------------------------------------------------------------------
%% Stage-1 (Eq. (3.3)): \|X^v-P^vH^v\|_F^2+alpha\|H^v-H^vZ^v\|_F^2+beta\|T\|_TNN+\|Z\|_F^2
%% Stage-2 (Eq. (4.23)): \|A-S\|_F^2+gamma\|S\|_F^2+eta*Tr(F'L_S F)
%                 alpha           beta            eta           gamma
%msrcv1           1               1               1             5
%yaleA            0.1             0.1             1             0.01
%yale             0.01            10              1             1
%ORL4             0.1             15              1             1
% 100leaves       0.01            1               10            5
% caltech         5               10              0.1           0.01(效果0.55)
%ORL3             0.01            10              5             10
% prokaryotic     0.5             10              1             0.1
% BBCSport        0.5             20              0.1           0.01
% Mnist           0.01            20              0.01          1
% BDGP            0.1             10              1             0.1
%% 初始化
clear;
clc;
% addpath('E:\MATLAB');
addpath(genpath(fileparts(mfilename('fullpath'))));
% 加载数据
load("dataset\prokaryotic.mat");
%% 运行选项
opts = struct();
opts.max_iter = 200;
opts.epsilon1 = 1e-4;
opts.rho = 1e-1;
opts.c = 1.5;
opts.rho_max = 1e8;
opts.verbose = false;
%% 参数设置
k= length(unique(Y)); % 类数
viewnum = length(X); % 视图数
num_runs = 1; % 实验次数
% 标准化
for i=1:viewnum
    X{i}=normalize(X{i},2,'range',[0,1])';
end

%% 超参数 (prokaryotic, Table 2: alpha=0.5, beta=10, eta=1, gamma=0.1)
alpha=0.5;
beta=10;
eta=1;
gamma=0.1;
%% 实验及结果分析
acc_list = zeros(1, num_runs);
ari_list = zeros(1, num_runs);
nmi_list = zeros(1, num_runs);
tic
for run = 1:num_runs
[result, S_bar,A,S] = MVCGKB(X,alpha,beta,eta,gamma,Y,opts);
acc_list(run) = result(1);
ari_list(run) = result(2);
nmi_list(run) = result(3);

disp(run)
% disp(result)
end
toc
% 输出平均性能
disp('平均性能:');
disp(['ACC: ', num2str(mean(acc_list)), ' ± ', num2str(std(acc_list))]);
disp(['ARI: ', num2str(mean(ari_list)), ' ± ', num2str(std(ari_list))]);
disp(['NMI: ', num2str(mean(nmi_list)), ' ± ', num2str(std(nmi_list))]);
%% Block Analysis
% imshow(S_bar,[])
% [normA_K,normA_K1,num_Ablocks]=block(A,k);
% fprintf('||A||_K = %.1f, ||A||_{K+1} = %.2f, blocks = %.0f\n', ...
%     normA_K, normA_K1, num_Ablocks);
% [normS_K,normS_K1,num_blocks]=block(S_bar,k);
% fprintf('||S||_K = %.1f, ||S||_{K+1} = %.2f, blocks = %.0f\n', ...
%     normS_K, normS_K1, num_blocks);
%% plot convergence
% err(1)=[];
% err=err(1:60);
% yy=err_list2;
% xx=1:1:length(yy);
% plot(xx,yy,'--b','MarkerIndices',1:2:length(yy), ...
%     'Marker','pentagram',...
%     'LineWidth',1.1, ...
%     'MarkerSize',3, ...
%     'MarkerEdgeColor','r')
% xlabel('Iteration')
% ylabel('err_2')
