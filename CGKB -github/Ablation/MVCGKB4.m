function [result,S_bar,A,S] = MVCGKB4(X, alpha, beta, eta, gamma, Ytrue, opts)
% 去掉一阶段TNN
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
Z = learn_Z_stage1_nTNN(X, alpha, beta, opts);   % 不加噪声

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
