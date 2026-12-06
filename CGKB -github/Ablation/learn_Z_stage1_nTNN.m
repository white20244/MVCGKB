function Z = learn_Z_stage1_nTNN(X, alpha, beta, opts)
% 去掉一阶段TNN
if nargin < 4
    opts = struct();
end

if ~isfield(opts, 'max_iter'), opts.max_iter = 200; end
if ~isfield(opts, 'epsilon1'), opts.epsilon1 = 1e-6; end

max_iter = opts.max_iter;
epsilon1 = opts.epsilon1;

%% Dimensions
V = length(X);
n = size(X{1}, 2);
for v = 2:V
    if size(X{v}, 2) ~= n
        error('All views must have the same number of samples.');
    end
end

%% Initialization (single SVD per view: rank m_v + P^(v))
P = cell(V, 1);
H = cell(V, 1);
Z = zeros(n, n, V);
mv_list = zeros(V, 1);

for v = 1:V
    Xv = X{v};
    if issparse(Xv)
        Xv = full(Xv);   % svd does not support sparse; densify (n is small)
    end
    [U, Ss, ~] = svd(Xv, 'econ');
    mv = sum(diag(Ss) > max(size(Xv)) * eps(Ss(1,1)));   % same tolerance as rank()
    mv_list(v) = mv;
    P{v} = U(:, 1:mv);
    H{v} = P{v}' * Xv;
    Z(:,:,v) = constructW_PKN(Xv, 15);
end

%% Main alternating-minimization iteration (no ADMM: Z has a closed form)
for iter = 1:max_iter

    Z_old = Z;

    % Step 1: Update P^(v), Eq. (4.4) (polar factor of M = X^(v) (H^(v))')
    % Tall views (d_v >> m_v): compute the polar factor through the Gram
    % matrix (M'*M, eig) which avoids the expensive full SVD; a tall M'*M
    % GEMM is much cheaper than zgesdd.  Rank-deficient case falls back to
    % the exact SVD, so P^(v) always equals U*V' up to round-off.
    for v = 1:V
        M = X{v} * H{v}';
        if size(M, 1) > 2 * size(M, 2)          % clearly tall -> Gram path
            G = M' * M;                          % m_v x m_v Hermitian
            G = (G + G') / 2;
            [Ve, De] = eig(G);
            d = real(diag(De));
            thr = max(d) * 1e-12;
            keep = d > thr;
            if all(keep)
                s = sqrt(max(d, 0));
                P{v} = M * (Ve * diag(1 ./ s) * Ve');   % = U*V'
            elseif ~any(keep)
                P{v} = M;                              % M ~ 0
            else
                [U, ~, Vv] = svd(M, 'econ');           % exact fallback
                P{v} = U * Vv';
            end
        else
            [U, ~, Vv] = svd(M, 'econ');
            P{v} = U * Vv';
        end
    end

    % Step 2: Update H^(v), Eq. (4.6)
    for v = 1:V
        Xv = X{v}; Pv = P{v};
        Qz = eye(n) - Z(:,:,v);
        M = eye(n) + alpha * (Qz * Qz');         % SPD -> Cholesky solve
        H{v} = (Pv' * Xv) / M;
    end

    % Step 3: Update Z^(v)  (closed form, per view)
    % (alpha*(H^(v))'H^(v) + I) Z^(v) = alpha*(H^(v))'H^(v)
    %   <=>  Z^(v) = alpha*(H^(v))' * (I + alpha*H^(v)(H^(v))')^{-1} * H^(v)
    for v = 1:V
        Hv = H{v};
        mv = mv_list(v);
        if mv == 0
            Z(:,:,v) = zeros(n);                 % rank-0 view contributes nothing
            continue;
        end
        Z(:,:,v) = alpha * (Hv' * ((eye(mv) + alpha * (Hv * Hv')) \ Hv));
    end

    % Step 4: Convergence check (Z determines P and H, so Z alone suffices)
    relative_change = norm(Z(:) - Z_old(:)) / max(1, norm(Z_old(:)));
    if relative_change < epsilon1
        break;
    end
end

end
