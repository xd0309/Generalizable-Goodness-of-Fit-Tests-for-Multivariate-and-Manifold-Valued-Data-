%Wishart Under H0，fixed degree of freedom, varied sample size
clear; close all;
tic

% 参数设置
sigma = [3 6; 6 15];
df = 3;
N = 200;
lambda = 0.7;
B = 1000;
A_boot = 1000;
k = 10;
alpha = 0.05;

current_N = N;
current_n = round(current_N * lambda);
m = current_N - current_n;

% ---- 生成数据 ----
x  = zeros(2, 2, current_N);
U  = zeros(2, 2, current_N);
V  = zeros(current_N, 3);
Xv = zeros(current_N, 3);
for ind = 1:current_N
    x(:,:,ind)  = wishrnd(sigma, df);
    U(:,:,ind)  = logm(x(:,:,ind));
    V(ind,:)    = vecd2(U(:,:,ind));
    Xv(ind,:)   = vecd2(x(:,:,ind));
end

Xv1 = Xv(1:current_n, :);
Xv2 = Xv((current_n+1):end, :);

% ---- 估计参数 ----
[Cov, optimal_df] = estimate_wishart_mle(x(:,:,1:current_n));

% ---- Bootstrap 估参数 ----
dfhat = zeros(1, A_boot);
Vopt  = cell(1, A_boot);
parfor i = 1:A_boot
    Boot = zeros(2,2,current_n);
    for j = 1:current_n
        Boot(:,:,j) = wishrnd(Cov, optimal_df);
    end
    [Vopt{i}, dfhat(i)] = estimate_wishart_mle(Boot);
end
dfhatm = mean(dfhat);
Voptm  = get_mean_of_matrices(Vopt);

% ---- 测试 ----
rejectK = zeros(1, B);
rejectB = zeros(1, B);
parfor pind = 1:B
    Y  = zeros(2,2,m);
    Wv = zeros(m,3);
    for cind = 1:m
        Y(:,:,cind) = wishrnd(Voptm, dfhatm);
        Wv(cind,:)  = vecdS2(Y(:,:,cind));
    end
    rejectK(pind) = KNNTEST(Xv2, Wv, alpha, k);
    rejectB(pind) = KNNTEST_BOOT6(Xv1, Xv2, Wv, ...
                    alpha, k, B);
end

toc

% ================= 汇总：size + 95% CI =================
pK = mean(rejectK);  pE = mean(rejectB);
SE_K = sqrt(pK*(1-pK)/B);  SE_B = sqrt(pE*(1-pE)/B);
CI_K_lo = max(pK - 1.96*SE_K, 0);  CI_K_hi = min(pK + 1.96*SE_K, 1);
CI_B_lo = max(pE - 1.96*SE_B, 0);  CI_B_hi = min(pE + 1.96*SE_B, 1);

fprintf('\n=== Size with 95%% CI (N=%d, B=%d, A_boot=%d, A_perm=%d, lambda=%.1f, d=2 SPD) ===\n', ...
    N, B, A_boot, A_perm, lambda);
fprintf('KNNTEST   : size = %.4f [%.4f, %.4f]\n', pK, CI_K_lo, CI_K_hi);
fprintf('Boot : size = %.4f [%.4f, %.4f]\n', pE, CI_B_lo, CI_B_hi);

fprintf('\n=== CI 是否包含 alpha=%.2f ===\n', alpha);
cK = (CI_K_lo <= alpha) && (CI_K_hi >= alpha);
cE = (CI_B_lo <= alpha) && (CI_B_hi >= alpha);
fprintf('KNNTEST   : 含0.05? %d\n', cK);
fprintf('Boot  : 含0.05? %d\n', cE);

% ================= 保存 =================
save('HenzsvsBoot_Wish_11_15_1.mat', ...
    'pK', 'pE', 'CI_K_lo', 'CI_K_hi', 'CI_B_lo', 'CI_B_hi', ...
    'rejectK', 'rejectB', ...
    'N', 'lambda', 'B', 'A_boot', 'A_perm', 'k', 'alpha');
fprintf('\n结果已保存到 HenzsvsBoot_Wish_11_15_1.mat\n');




%% 2-D Manifold Study with variate sample size.
% X from Wishart, Y from lognormal.
% Euclidean Distance.
% Using parametric bootstrap for estimation

clear
tic

% Parameters
sigma = [3 6; 6 15];  % Covariance matrix
df = 3;               % Degrees of freedom for Wishart
lambda = 0.7;         % Split ratio
B = 1000;             % Number of test iterations
A = 1000;             % Number of bootstrap samples
k = 10;                % k for k-NN test
alpha = 0.05;         % Significance level

% Sample sizes to test
N_values= 200;  % Renamed from 'n' to avoid confusion


% Start parallel pool
if isempty(gcp('nocreate'))
    parpool;
end


    current_N = N_values  ;
    current_n = round(current_N * lambda);
    m = current_N - current_n;
    
    % Preallocate arrays
    x = zeros(2, 2, current_N);
    U = zeros(2, 2, current_N);
    V = zeros(current_N, 3);
    Xv = zeros(current_N, 3);
    
    % Generate data
    for ind = 1:current_N
        x(:, :, ind) = wishrnd(sigma, df);
        U(:, :, ind) = logm(x(:, :, ind));
        V(ind, :) = vecd2(U(:, :, ind));
        Xv(ind, :) = vecd2(x(:, :, ind));
    end
    
    % Split data
     Xv1 = Xv(1:current_n, :);
    Xv2 = Xv(current_n+1:current_N, :);
    V1 = V(1:current_n, :);
    V2 = V(current_n+1:current_N, :);
    
    % Bootstrap
    a = mean(V1);
    b = cov1para(V1);
    ahat = cell(A, 1);
    bhat = cell(A, 1);
    
    for i = 1:A
        Boot = mvnrnd(a, b, current_n);
        ahat{i} = mean(Boot);
        bhat{i} = cov1para(Boot);
    end
    
    % Estimation
    amat = cell2mat(ahat);
    muhat = mean(amat);
    
    % Calculate sighat
    sighat = zeros(3, 3);
    for l = 1:A
        sighat = sighat + bhat{l};
    end
    sighat = sighat / A;
    
    % Testing
    RejectK = zeros(1, B);
    RejectB = zeros(1, B);
    Rv = zeros(m, 3);  % Preallocate
    
    for pind = 1:B
        S = mvnrnd(muhat, sighat, m);
        R = dataexp(S);
        
        for ind = 1:m
            Rv(ind, :) = vecd2(R(:, :, ind));
        end
        
        RejectK(pind) = KNNTEST(Xv2, Rv, alpha, k);
        RejectB(pind) = KNNTEST_BOOT6(Xv1, Xv2, Rv, alpha, k, B);
    end
    
    powerK   = mean(RejectK);
    powerB   = mean(RejectB);
% 

toc

SE_K = sqrt(powerK * (1 - powerK) / B);
SE_B = sqrt(powerB * (1 - powerB) / B);
CI_K_lo = max(powerK - 1.96 * SE_K, 0);
CI_K_hi = min(powerK + 1.96 * SE_K, 1);
CI_B_lo = max(powerB - 1.96 * SE_B, 0);
CI_B_hi = min(powerB + 1.96 * SE_B, 1);

fprintf('\n=== Power (HA) with 95%% CI ===\n');
fprintf('N=%d, lambda=%.1f, k=%d, B=%d, A=%d\n', N_values, lambda, k, B, A);
fprintf('零分布：log 空间正态 → dataexp → lognormal SPD\n');
fprintf('KNNTEST      : power = %.4f [%.4f, %.4f]\n', powerK, CI_K_lo, CI_K_hi);
fprintf('KNNTEST_BOOT6: power = %.4f [%.4f, %.4f]\n', powerB, CI_B_lo, CI_B_hi);
fprintf('Difference (K - B): %.4f\n', powerK - powerB);

% ================= 保存 =================
save('HenzsvsBoot_Wish_11_15_2.mat', ...
    'powerK', 'powerB', 'CI_K_lo', 'CI_K_hi', 'CI_B_lo', 'CI_B_hi', ...
    'RejectK', 'RejectB', ...
    'sigma', 'df', 'sighat', ...
    'N_values', 'lambda', 'B', 'A', 'k', 'alpha');
fprintf('\n结果已保存到 HenzsvsBoot_Wish_11_15_2.mat\n');


