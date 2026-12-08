function sigma=cov1para(x)
% Ledoit-Wolf shrinkage covariance estimator
% x: input data matrix (n x p), n samples, p features
% sigma: shrunk covariance matrix (p x p)

[n, p] = size(x);

% De-mean data
x = x - repmat(mean(x,1), n, 1);

% Sample covariance matrix
S = (x' * x) / n;

% Compute shrinkage target: diagonal matrix with average variance
mean_var = trace(S) / p;
F = mean_var * eye(p);

% Compute optimal shrinkage coefficient (Ledoit-Wolf formula)
S_squared = S^2;
delta = (n/((n-1)*p)) * (trace(S_squared) - trace(S)^2/p);

beta = 0;  % sum of squared off-diagonal elements of S
for i=1:p
    for j=1:p
        if i~=j
            beta = beta + S(i,j)^2;
        end
    end
end
beta = (n/((n-1)*p)) * beta;

shrinkage = max(0, min(1, delta / beta));

% Apply shrinkage
sigma = shrinkage * F + (1 - shrinkage) * S;
end
