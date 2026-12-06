function [result,S_bar,A,S] = MVCGKB(X, alpha, beta, eta, gamma, Ytrue, opts)
% MVCGKB  多视图聚类: 图学习 Stage-1 (Eq. (3.3)) + k-block 学习 Stage-2 (Eq. (3.4)).
%
% 符号与论文一致:
%   X^(v)  : 第 v 个视图的数据          P^(v) : 投影矩阵
%   H^(v)  : 潜在表示                   Z^(v) : 自表示矩阵
%   Z      : 自表示张量 (tensor)        T     : 辅助张量
%   Q      : Lagrange 乘子              S     : 相似度矩阵
%   S_tilde= (S+S')/2                   S_bar : 块对角化后的相似度矩阵
%   A_tilde= sum_v(|Z^(v)|+|(Z^(v))'|)/2,  A : Sinkhorn 双随机化后的初始相似度矩阵
%   F      : 谱嵌入                     L_S   : S_tilde 的 Laplacian
%   alpha  : 第一阶段 ||H-HZ||_F^2 的权重 (Eq. (4.1))
%   beta   : 第一阶段 ||T||_TNN 的权重    (Eq. (4.1))
%   eta    : 第二阶段 Tr(F' L_S F) 的权重 (Eq. (4.23)), 按 Algorithm 4.2 每轮翻倍
%   gamma  : 第二阶段 ||S||_F^2 的权重    (Eq. (4.23))
%   Y      : 聚类标签 (Eq. (4.37), Y = G * Y_bar)
%
% 耗时环节均使用快速实现:
%   - learn_Z_stage1_fast : 快速 TNN prox (半谱 + Gram-eig), Woodbury 求解 Z,
%                           单次 SVD 初始化
%   - solveZ_KKT_fast     : 用 Schur 补 + lsqminnorm 代替 pinv(2n x 2n)
%   - 共识图 A_tilde 的构建改为三维向量化
%
% 聚类: 对 k-block 矩阵 S_tilde 做连通分量 (DM 分解).

if nargin < 7 || isempty(opts)
    opts = struct();
end

% ---- option defaults ----
if ~isfield(opts, 'max_iter'),  opts.max_iter  = 500;  end
if ~isfield(opts, 'epsilon1'),  opts.epsilon1  = 1e-3; end
if ~isfield(opts, 'rho'),       opts.rho       = 1e-1; end
if ~isfield(opts, 'c'),         opts.c         = 1.5;  end
if ~isfield(opts, 'rho_max'),   opts.rho_max   = 1e8;  end
if ~isfield(opts, 'verbose'),   opts.verbose   = true; end

max_iter = opts.max_iter;
epsilon1 = opts.epsilon1;

%% parameter set
n = size(X{1}, 2);
k = length(unique(Ytrue));

%% graph learning (Stage-1, fast, same algorithm as Eq. (3.3))
Z = learn_Z_stage1_fast(X, alpha, beta, opts);   % 不加噪声

% consensus graph: A_tilde = sum_v (|Z^(v)| + |(Z^(v))'|)/2, then A = Sinkhorn(A_tilde)
A_tilde = sum(abs((Z + permute(Z, [2 1 3])) / 2), 3);
A = sinkhorn(A_tilde);

%% k-block learning (Stage-2)
F = SPC(A,k);
S = zeros(n,n);
for s = 1:max_iter
    S_old = S;
    S  = solveZ_KKT_fast(A, F, eta, gamma, opts.verbose);
    S_tilde = (S + S') / 2;
    L_S = eye(n) - S_tilde;
    [F, ~, ev] = eig1(L_S, k, 0);

    epsilon = 1e-11;
    normS_K = sum(ev(1:k));   % ||S||_K: sum of the k smallest eigenvalues of L_S
    if normS_K > epsilon
        eta = eta * 2;
    end
    %% convergence
    if norm(abs(S-S_old),'fro') < epsilon1
        break
    end
end

%% clustering (Eq. (4.35)-(4.37))
[S_bar, G, Y_bar] = DM_BlockDiag(S_tilde);
Y = G * Y_bar;

result = Clustering8Measure(Ytrue, Y);

end
