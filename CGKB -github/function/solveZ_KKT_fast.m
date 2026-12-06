function S = solveZ_KKT_fast(A, F, eta, gamma, verbose)
% solveZ_KKT_fast  Solve the k-block sub-problem (4.25) by a semismooth Newton
% method (Schur-complement accelerated).
%
% Naive per Newton step:  d = pinv(J) * res      (SVD pseudo-inverse of a 2n x 2n J)
% This version:           use the Schur complement to reduce J d = res to the
%                         n x n system Sc v = rhs, solve it with lsqminnorm,
%                         then back-substitute u.
%
% J = [-diag(D_row), -Support; -Support', -diag(D_col)], null space span{[1; -1]}.
% Since S only depends on a*1' + 1*b', any solution of J d = res (up to a
% null-space vector) gives the same update of S, so the result matches the
% pinv version.
%
% Original problem (Eq. (4.25)):
%   min ||A-S||_F^2 - eta*<S, F F'> + gamma*||S||_F^2
%   s.t. S>=0, S*1=1, S'*1=1
% Equivalent to min ||S-C||_F^2,  C = (2A + eta*F*F')/(2*(1+gamma))
% Dual form S = max(0, C + a*1' + 1*b'), semismooth Newton + backtracking
% line search (Eqs. (4.31)-(4.33), Algorithm 4.1).

if nargin < 5, verbose = false; end

    n = size(A, 1);

    C = (2 * A + eta * (F * F')) / (2 * (1 + gamma));

    a = zeros(n, 1);
    b = zeros(n, 1);

    max_iter = 100;
    tol      = 1e-6;

    for iter = 1:max_iter
        S_free = C + a * ones(1,n) + ones(n,1) * b';
        S = max(0, S_free);

        r_row = sum(S, 2) - 1;   % n x 1
        r_col = sum(S, 1)' - 1;  % n x 1
        res   = [r_row; r_col];
        res_norm = norm(res);

        if verbose, fprintf('Iter %3d: residual = %.6e\n', iter, res_norm); end
        if res_norm < tol
            break;
        end

        % ---- Newton direction: J d = res, J = [-D_row, -Support; -Support', -D_col] ----
        support = (S_free > 0);
        D_row = sum(support, 2);   % row active counts
        D_col = sum(support, 1)';  % col active counts

        if all(D_row > 0)
            Support = double(support);
            invDr = 1 ./ D_row;
            % Schur complement of J w.r.t. top-left block:
            %   Sc = Support' * diag(1./D_row) * Support - diag(D_col)
            %   rhs = r_col - Support' * (r_row ./ D_row)
            Sc = (Support' * (Support .* invDr)) - diag(D_col);
            rhs = r_col - (Support' * (r_row .* invDr));
            v = lsqminnorm(Sc, rhs);          % min-norm solve (Sc singular)
            u = -(r_row + Support * v) .* invDr;    % back-substitute
            d = [u; v];
        else
            % degenerate row (empty active set) - fall back to full system
            J = [-diag(D_row), -double(support); -double(support)', -diag(D_col)];
            d = lsqminnorm(J, res);
        end

        % ---- backtracking line search ----
        step = 1.0;
        for ls = 1:20
            a_new = a + step * d(1:n);
            b_new = b + step * d(n+1:2*n);

            S_free_new = C + a_new * ones(1,n) + ones(n,1) * b_new';
            S_new = max(0, S_free_new);
            r_new = [sum(S_new,2)-1; sum(S_new,1)'-1];

            if norm(r_new) < res_norm
                a = a_new;
                b = b_new;
                break;
            end
            step = step * 0.5;
        end
    end

    S = max(0, C + a * ones(1,n) + ones(n,1) * b');
    S(S < 1e-12) = 0;   % numerical cleanup

    if verbose, fprintf('>>> Final residual: %.6e\n', norm([sum(S,2)-1; sum(S,1)'-1])); end
end
