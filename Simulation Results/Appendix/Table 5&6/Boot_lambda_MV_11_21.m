% d=2: H0 = N(0,I)，HA = U(0,1)^2
% 扫 lambda，KNNTEST vs KNNTEST_BOOT6，bootstrap 估 mu/Sigma，报告 size/power + CI
clear; close all;
tic

% ================= 参数设置 =================
k_list      = 10;
lambda_list = 0.1:0.2:0.9;
alpha       = 0.05;
n_sim       = 500;
B_boot      = 10;     % KNNTEST_BOOT6 的自助次数
A_boot      = 10;     % 估参数 bootstrap 次数
d_fixed     = 2;
N_fixed     = 200;

dist_list = [0, 1];      % 0 = H0 (N(0,I))，1 = HA (U(0,1)^d)
nD = numel(dist_list);
nK = numel(k_list);
nL = numel(lambda_list);

rejK_all = zeros(nK, nL, nD, n_sim);
rejB_all = zeros(nK, nL, nD, n_sim);

if isempty(gcp('nocreate'))
    parpool;
end

% ================= 主循环 =================
parfor cind = 1:n_sim
    mu0  = zeros(1, d_fixed);
    sig0 = eye(d_fixed);

    rejK = zeros(nK, nL, nD);
    rejB = zeros(nK, nL, nD);

    for dind = 1:nD
        is_HA = dist_list(dind) == 1;

        if ~is_HA
            x = mvnrnd(mu0, sig0, N_fixed);          % H0
        else
            x = rand(N_fixed, d_fixed);              % HA
        end

        perm_idx = randperm(N_fixed);

        for lind = 1:nL
            current_lambda = lambda_list(lind);
            n1 = floor(current_lambda * N_fixed);
            n2 = N_fixed - n1;

            train_idx = perm_idx(1:n1);
            test_idx  = perm_idx(n1+1:end);

            X1 = x(train_idx, :);
            X2 = x(test_idx,  :);

            % ---- 单次估参数（KNNTEST 的 y 用）----
            mu_hat    = mean(X1, 1);
            sigma_hat = cov(X1, 1);

            % ================= Bootstrap 估参数（仿 Wishart 结构）=================
            mu_b_all = zeros(A_boot, d_fixed);
            S_b_all  = zeros(A_boot, d_fixed, d_fixed);
            for i = 1:A_boot
                % 从 X1 有放回抽（非参数 bootstrap）
                idx_b = randi(n1, n1, 1);
                X1_b  = X1(idx_b, :);

                mu_b_all(i,:)   = mean(X1_b, 1);
                S_b_all(i,:,:)  = cov(X1_b, 1);
            end
            mu_hat_boot    = mean(mu_b_all, 1);            % 1 x d
            Sigma_hat_boot = squeeze(mean(S_b_all, 1));    % d x d

            % y 用 bootstrap 平均参数生成（更稳）
            y = mvnrnd(mu_hat_boot, Sigma_hat_boot, n2);

            for kind = 1:nK               

                % (1) Henze 渐近检验（y 用 bootstrap 平均参数）
                rejK(kind, lind, dind) = KNNTEST(X2, y, alpha, k_list);

                % (2) 参数自助检验
                rejB(kind, lind, dind) = KNNTEST_BOOT6(X1, X2, y, ...
                    alpha, k_list, B_boot);
            end
        end
    end

    rejK_all(:, :, :, cind) = rejK;
    rejB_all(:, :, :, cind) = rejB;
end

toc

% ================= 汇总：size/power + 95% CI =================
pK = mean(rejK_all, 4);
pB = mean(rejB_all, 4);

SE_K = sqrt(pK .* (1 - pK) / n_sim);
SE_B = sqrt(pB .* (1 - pB) / n_sim);
CI_K_lo = max(pK - 1.96*SE_K, 0);  CI_K_hi = min(pK + 1.96*SE_K, 1);
CI_B_lo = max(pB - 1.96*SE_B, 0);  CI_B_hi = min(pB + 1.96*SE_B, 1);

% ================= 打印 =================
for dind = 1:nD
    if dist_list(dind) == 0
        tag = 'H0 (size)';
    else
        tag = 'HA (power)';
    end
    fprintf('\n=== %s, d=%d, N=%d, n_sim=%d, B_boot=%d, A_boot=%d ===\n', ...
        tag, d_fixed, N_fixed, n_sim, B_boot, A_boot);

    for kind = 1:nK
        fprintf('\n--- k = %d ---\n', k_list(kind));
        fprintf('%-8s  %-30s  %-30s\n', 'lambda', 'KNNTEST (rate [CI])', 'KNNTEST_BOOT6 (rate [CI])');
        for lind = 1:nL
            fprintf('%-8.1f  %.4f [%.4f, %.4f]          %.4f [%.4f, %.4f]\n', ...
                lambda_list(lind), ...
                pK(kind,lind,dind), CI_K_lo(kind,lind,dind), CI_K_hi(kind,lind,dind), ...
                pB(kind,lind,dind), CI_B_lo(kind,lind,dind), CI_B_hi(kind,lind,dind));
        end
    end
end

% H0 下 CI 是否含 0.05
fprintf('\n=== H0 下 CI 是否包含 alpha=%.2f ===\n', alpha);
for kind = 1:nK
    for lind = 1:nL
        dind = find(dist_list == 0, 1);
        if isempty(dind); continue; end
        cK = (CI_K_lo(kind,lind,dind) <= alpha) && (CI_K_hi(kind,lind,dind) >= alpha);
        cB = (CI_B_lo(kind,lind,dind) <= alpha) && (CI_B_hi(kind,lind,dind) >= alpha);
        fprintf('k=%d, lambda=%.1f: KNNTEST 含0.05? %d, BOOT6 含0.05? %d\n', ...
            k_list(kind), lambda_list(lind), cK, cB);
    end
end

% ================= 保存 =================
save('Boot_lambda_MV_11_21.mat', ...
    'pK', 'pB', 'CI_K_lo', 'CI_K_hi', 'CI_B_lo', 'CI_B_hi', ...
    'rejK_all', 'rejB_all', ...
    'k_list', 'lambda_list', 'dist_list', 'alpha', ...
    'n_sim', 'B_boot', 'A_boot', 'd_fixed', 'N_fixed');
fprintf('\n结果已保存到 Boot_lambda_MV_11_21.mat\n');


%%
% d=2: H0 = N(0,I)，HA = U(0,1)^2
% 固定 lambda = 0.7，扫描不同的 k 值，回应审稿人关于固定 k 的质疑
% KNNTEST vs KNNTEST_BOOT6，bootstrap 估 mu/Sigma，报告 size/power + CI
clear; close all;
tic

% ================= 参数设置 =================
k_list      = [3, 5, 7, 10];   % 扫描不同的 k 值
lambda      = 0.7;             % 固定 lambda
alpha       = 0.05;
n_sim       = 1000;
B_boot      = 1000;            % KNNTEST_BOOT6 的自助次数
A_boot      = 1000;            % 估参数 bootstrap 次数
d_fixed     = 2;
N_fixed     = 200;

dist_list = [0, 1];            % 0 = H0 (N(0,I))，1 = HA (U(0,1)^d)
nD = numel(dist_list);
nK = numel(k_list);

% 维度变为：nK x nD x n_sim (去掉了 nL 维度)
rejK_all = zeros(nK, nD, n_sim);
rejB_all = zeros(nK, nD, n_sim);

if isempty(gcp('nocreate'))
    parpool;
end

% ================= 主循环 =================
parfor cind = 1:n_sim
    mu0  = zeros(1, d_fixed);
    sig0 = eye(d_fixed);

    rejK = zeros(nK, nD);
    rejB = zeros(nK, nD);

    for dind = 1:nD
        is_HA = dist_list(dind) == 1;

        if ~is_HA
            x = mvnrnd(mu0, sig0, N_fixed);          % H0
        else
            x = rand(N_fixed, d_fixed);              % HA
        end

        perm_idx = randperm(N_fixed);
        
        % lambda 已固定为 0.7
        n1 = floor(lambda * N_fixed);
        n2 = N_fixed - n1;

        train_idx = perm_idx(1:n1);
        test_idx  = perm_idx(n1+1:end);

        X1 = x(train_idx, :);
        X2 = x(test_idx,  :);

        % ---- 单次估参数（KNNTEST 的 y 用）----
        mu_hat    = mean(X1, 1);
        sigma_hat = cov(X1, 1);

        % ================= Bootstrap 估参数 =================
        mu_b_all = zeros(A_boot, d_fixed);
        S_b_all  = zeros(A_boot, d_fixed, d_fixed);
        for i = 1:A_boot
            % 从 X1 有放回抽（非参数 bootstrap）
            idx_b = randi(n1, n1, 1);
            X1_b  = X1(idx_b, :);

            mu_b_all(i,:)   = mean(X1_b, 1);
            S_b_all(i,:,:)  = cov(X1_b, 1);
        end
        mu_hat_boot    = mean(mu_b_all, 1);            % 1 x d
        Sigma_hat_boot = squeeze(mean(S_b_all, 1));    % d x d

        % y 用 bootstrap 平均参数生成（更稳）
        y = mvnrnd(mu_hat_boot, Sigma_hat_boot, n2);

        for kind = 1:nK
            kk = k_list(kind);

            % (1) Henze 渐近检验（y 用 bootstrap 平均参数）
            rejK(kind, dind) = KNNTEST(X2, y, alpha, kk);

            % (2) 参数自助检验
            rejB(kind, dind) = KNNTEST_BOOT6(X1, X2, y, ...
                alpha, kk, B_boot);
        end
    end

    rejK_all(:, :, cind) = rejK;
    rejB_all(:, :, cind) = rejB;
end

toc

% ================= 汇总：size/power + 95% CI =================
pK = mean(rejK_all, 3);
pB = mean(rejB_all, 3);

SE_K = sqrt(pK .* (1 - pK) / n_sim);
SE_B = sqrt(pB .* (1 - pB) / n_sim);
CI_K_lo = max(pK - 1.96*SE_K, 0);  CI_K_hi = min(pK + 1.96*SE_K, 1);
CI_B_lo = max(pB - 1.96*SE_B, 0);  CI_B_hi = min(pB + 1.96*SE_B, 1);

% ================= 打印 =================
for dind = 1:nD
    if dist_list(dind) == 0
        tag = 'H0 (size)';
    else
        tag = 'HA (power)';
    end
    fprintf('\n=== %s, d=%d, N=%d, lambda=%.1f, n_sim=%d, B_boot=%d, A_boot=%d ===\n', ...
        tag, d_fixed, N_fixed, lambda, n_sim, B_boot, A_boot);

    fprintf('%-8s  %-30s  %-30s\n', 'k', 'KNNTEST (rate [CI])', 'KNNTEST_BOOT6 (rate [CI])');
    for kind = 1:nK
        fprintf('%-8d  %.4f [%.4f, %.4f]          %.4f [%.4f, %.4f]\n', ...
            k_list(kind), ...
            pK(kind, dind), CI_K_lo(kind, dind), CI_K_hi(kind, dind), ...
            pB(kind, dind), CI_B_lo(kind, dind), CI_B_hi(kind, dind));
    end
end

% H0 下 CI 是否含 0.05
fprintf('\n=== H0 下 CI 是否包含 alpha=%.2f ===\n', alpha);
dind = find(dist_list == 0, 1);
if ~isempty(dind)
    for kind = 1:nK
        cK = (CI_K_lo(kind, dind) <= alpha) && (CI_K_hi(kind, dind) >= alpha);
        cB = (CI_B_lo(kind, dind) <= alpha) && (CI_B_hi(kind, dind) >= alpha);
        fprintf('k=%d: KNNTEST 含0.05? %d, BOOT6 含0.05? %d\n', ...
            k_list(kind), cK, cB);
    end
end

% ================= 保存 =================
save('HenzevsBoot_MV_11_21_2.mat', ...
    'pK', 'pB', 'CI_K_lo', 'CI_K_hi', 'CI_B_lo', 'CI_B_hi', ...
    'rejK_all', 'rejB_all', ...
    'k_list', 'lambda', 'dist_list', 'alpha', ...
    'n_sim', 'B_boot', 'A_boot', 'd_fixed', 'N_fixed');
fprintf('\n结果已保存到 HenzevsBoot_MV_11_21_2.mat\n');