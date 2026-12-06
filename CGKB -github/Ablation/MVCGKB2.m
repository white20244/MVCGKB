function [result,S_bar,A,S] = MVCGKB2(X, alpha, beta, eta, gamma, Ytrue, opts)
% Sinkhorn求解S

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

%% graph learning (fast stage-1, same algorithm)
Z = learn_Z_stage1_fast(X, alpha, beta, opts);   % 不加噪声

% consensus graph: A_tilde = sum_v (|Z^(v)| + |(Z^(v))'|)/2, then A = Sinkhorn(A_tilde)
A_tilde = sum(abs((Z + permute(Z, [2 1 3])) / 2), 3);
A = sinkhorn(A_tilde);

%% k-block learning
F = SPC(A,k);
flag = 0;
S = zeros(n,n);
for s = 1:max_iter
    S_old = S;
     S = solveS_QSinkhorn(A, F, eta, gamma, 1000, 1e-6, 'false');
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

%% clustering
% NOTE: cluster on the k-block matrix S_tilde (not the stage-1 consensus
% graph A, which is dense and yields a single connected component).
S_bar = S_tilde;
[Y, binsize] = conncomp(graph(S_tilde));
Y = Y';

if length(binsize) == k
    flag = 1;
else
    warning('MVCGKB:cluster', 'Cannot find %d clusters (found %d, eta = %.3g).', ...
        k, length(binsize), eta);
end

result = Clustering8Measure(Ytrue, Y);

end
