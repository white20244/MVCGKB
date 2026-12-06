function Z = learn_Z_stage1_fast(X, alpha, beta, opts)
% learn_Z_stage1_fast  Stage-1 graph learning for MVCGKB (fast implementation).
% Solves Eq. (3.3) for the per-view self-representation matrices Z^(v); the
% optimization loop uses the following speed-ups over a naive implementation:
%
%   1) Init          : rank m_v + P^(v) obtained from a single SVD (original did two).
%   2) Z sub-problem : when the latent dim m_v < n, solve the n x n system
%                      (rho*I + 2*alpha*H'*H) * Z^(v) = Right  via the Woodbury
%                      formula, reducing it to an m_v x m_v solve.
%   3) prox_tnn      : real tensors have conjugate-symmetric FFT slices, so
%                      only the first half of the frontal slices needs an SVD;
%                      each SVD is computed via the Hermitian Gram matrix
%                      (eig) instead of a full complex zgesdd.  Same result,
%                      ~2-4x faster.
%
% Solve (Eq. (4.1)):
%   min  sum_v ||X^(v) - P^(v) H^(v)||_F^2
%        + alpha * sum_v ||H^(v) - H^(v) Z^(v)||_F^2
%        + ||Z||_F^2 + beta * ||T||_TNN
%   s.t. (P^(v))' P^(v) = I,  Z = T
% where Z is the tensor stacking {Z^(v)}, T is the auxiliary tensor and Q is
% the Lagrange multiplier (Eq. (4.2)).

if nargin < 4
    opts = struct();
end

if ~isfield(opts, 'max_iter'), opts.max_iter = 200; end
if ~isfield(opts, 'epsilon1'), opts.epsilon1 = 1e-6; end
if ~isfield(opts, 'rho'),      opts.rho      = 1e-1; end
if ~isfield(opts, 'c'),        opts.c        = 1.2;  end
if ~isfield(opts, 'rho_max'),  opts.rho_max  = 1e6;  end

max_iter = opts.max_iter;
epsilon1 = opts.epsilon1;
rho      = opts.rho;
c        = opts.c;
rho_max  = opts.rho_max;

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
Z = zeros(n, n, V);   % tensor Z = {Z^(v)}
T = zeros(n, n, V);   % auxiliary tensor T
Q = zeros(n, n, V);   % Lagrange multiplier Q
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

%% Main ADMM iteration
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

    % Step 3: Update Z^(v), Eq. (4.14)
    for v = 1:V
        Hv = H{v};
        G  = Hv' * Hv;
        Right = 2 * alpha * G + rho * (T(:,:,v) - Q(:,:,v));
        mv = mv_list(v);
        if mv > 0 && mv < n && alpha ~= 0
            invrho = 1 / (rho + 2);
            K = (Hv * Hv') * invrho + eye(mv) / (2 * alpha);   % m_v x m_v SPD
            W = K \ (Hv * Right);                              % m_v x n
            Z(:,:,v) = invrho * (Right - invrho * (Hv' * W));
        else
            Z(:,:,v) = (2 * alpha * G + (rho + 2) * eye(n)) \ Right; % direct SPD solve
        end
    end

    % Step 4: Update auxiliary tensor T via the fast TNN proximal operator, Eq. (4.16)
    T = prox_tnn_fast(Z + Q, beta / rho);

    % Step 5: Update Lagrange multiplier Q, Eq. (4.19)
    Q = Q + Z - T;

    % Step 6: Convergence check (Algorithm 4.2, line 9)
    primal_res = norm(Z(:) - T(:)) / max(1, norm(Z(:)));
    relative_change = norm(Z(:) - Z_old(:)) / max(1, norm(Z_old(:)));
    if primal_res < epsilon1 && relative_change < epsilon1
        break;
    end

    % Step 7: Update penalty parameter rho, Eq. (4.20)
    rho = min(c * rho, rho_max);
end
%calculate \|H-HZ\|_F
err1=0;
for i=1:V
    err1=err1+norm(H{v}-H{v}*Z(:,:,v),'fro');
end
fprintf('H-HS=%.2f',err1)
end


% ==============================================================
% Fast proximal operator of the tensor nuclear norm, Eq. (4.16):
%   T = prox_{tau*||.||_TNN}(B),  B = Z + Q/rho,  tau = beta/rho.
% B is real along mode 3, so Bf(:,:,k) = conj(Bf(:,:,n3+2-k)).
% Soft-thresholding commutes with conjugation => SVD only the first
% half of the frequency slices and mirror the rest.
% ==============================================================
function T = prox_tnn_fast(B, tau)

[n1, n2, n3] = size(B);

Bf = fft(B, [], 3);
Tf = zeros(n1, n2, n3);

nh = floor(n3 / 2) + 1;          % number of independent slices

for k = 1:nh
    M = Bf(:,:,k);
    G = M' * M;                  % Hermitian n2 x n2
    G = (G + G') / 2;            % enforce exact Hermitian symmetry
    [V, D] = eig(G);
    d = real(diag(D));
    thr = max(d) * 1e-12;        % rank tolerance (matches svd precision)
    keep = d > thr;
    if ~any(keep)
        Tf(:,:,k) = 0;           % all-zero slice
        continue;
    end
    s = sqrt(d(keep));
    U = M * V(:, keep) * diag(1 ./ s);   % left singular vectors
    sigma = max(s - tau, 0);             % soft-threshold singular values
    Tf(:,:,k) = U * diag(sigma) * V(:, keep)';
end

% mirror the remaining slices via conjugate symmetry
for k = nh+1:n3
    Tf(:,:,k) = conj(Tf(:,:,n3+2-k));
end

T = real(ifft(Tf, [], 3));

end
