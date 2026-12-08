%% Optimized KNN Incremental Cost Benchmark
clear; clc; close all;

%% ====================== Hyperparameter Config ======================
cfg.d = 5;
cfg.N_raw = 2000;
cfg.lambda = 0.7;
cfg.k_list = 1:10;

cfg.n_rep = 2000;    % Main benchmark replicates
cfg.n_warm = 50;     % JIT warmup rounds
cfg.n_comp_rep = 1000;% Component breakdown repeat times

% Predefined power for d=5, k=1~10
cfg.power_d5 = [0.753, 0.857, 0.906, 0.918, 0.923, 0.930, 0.934, 0.937, 0.940, 0.943]';

% Multivariate normal generator params
cfg.mu0 = zeros(1, cfg.d);
cfg.Sigma0 = eye(cfg.d);

% Derived sample sizes for raw X
cfg.n_train = round(cfg.lambda * cfg.N_raw);
cfg.n_test = cfg.N_raw - cfg.n_train;
% Z = [X2; Y], actual total samples M = cfg.n_test * 2
cfg.n2 = cfg.n_test;
cfg.n1 = cfg.n_test;

nk = length(cfg.k_list);
time_inc = zeros(nk, cfg.n_rep);
time_sort_global = zeros(1, cfg.n_rep);

%% ====================== Step1: Measure fixed sort cost ======================
fprintf('Measuring fixed global distance & sort overhead...\n');
for r = 1:cfg.n_rep
    Z = generate_split_data(cfg);
    M = size(Z,1);
    t0 = tic;
    D = pdist2(Z, Z);
    [~, ~] = sort(D, 2);
    time_sort_global(r) = toc(t0) * 1000;
end
mean_sort_ms = mean(time_sort_global);
fprintf('Fixed sort overhead: %.2f ms\n\n', mean_sort_ms);

%% ====================== Step2: JIT Warmup ======================
fprintf('Warmup iterations (%d)...\n', cfg.n_warm);
for r = 1:cfg.n_warm
    Z = generate_split_data(cfg);
    M = size(Z,1);
    D = pdist2(Z, Z);
    [~, idx] = sort(D, 2);
    for ki = 1:nk
        k = cfg.k_list(ki);
        [~, ~, ~, ~] = calc_knn_stats(idx, cfg, k, M);
    end
end
fprintf('Warmup finished.\n\n');

%% ====================== Step3: Main Benchmark Loop ======================
fprintf('=== KNN Incremental Benchmark Start ===\n');
fprintf('d=%d, Raw N=%d, replicates=%d, time unit: ms\n', cfg.d, cfg.N_raw, cfg.n_rep);
fprintf('Only k-dependent operations timed; global sort excluded (%.2f ms)\n\n', mean_sort_ms);
fprintf('Progress: 0%%');

for rep = 1:cfg.n_rep
    if mod(rep, 100) == 0
        fprintf('\b\b\b\b%3d%%', round(rep/cfg.n_rep*100));
    end
    Z = generate_split_data(cfg);
    M = size(Z,1);
    D = pdist2(Z, Z);
    [~, idx] = sort(D, 2);

    for ki = 1:nk
        k = cfg.k_list(ki);
        t_start = tic;
        [~, ~, ~, ~] = calc_knn_stats(idx, cfg, k, M);
        time_inc(ki, rep) = toc(t_start) * 1000;
    end
end
fprintf('\b\b\b\b100%%\nBenchmark complete.\n');

%% ====================== Step4: Component-wise Cost Breakdown ======================
Z_comp = generate_split_data(cfg);
M_comp = size(Z_comp,1);
D_comp = pdist2(Z_comp, Z_comp);
[~, idx_comp] = sort(D_comp, 2);

time_extract = zeros(nk,1);
time_graph = zeros(nk,1);
time_stat = zeros(nk,1);

for ki = 1:nk
    k = cfg.k_list(ki);

    % 1. Extract neighbor index only
    t0 = tic;
    for r = 1:cfg.n_comp_rep
        nn_idx = idx_comp(:, 2:k+1);
    end
    time_extract(ki) = toc(t0)/cfg.n_comp_rep * 1000;

    % 2. Sparse graph construction only
    nn_idx = idx_comp(:, 2:k+1);
    t0 = tic;
    for r = 1:cfg.n_comp_rep
        row_vec = (1:M_comp)';
        row_idx = repmat(row_vec, 1, k);
        a = sparse(row_idx(:), nn_idx(:), 1, M_comp, M_comp);
    end
    time_graph(ki) = toc(t0)/cfg.n_comp_rep * 1000;

    % 3. Statistic calculation only
    t0 = tic;
    for r = 1:cfg.n_comp_rep
        [L, E_L, Var_L, ~] = calc_knn_stats(idx_comp, cfg, k, M_comp);
    end
    time_stat(ki) = toc(t0)/cfg.n_comp_rep * 1000;
end

%% ====================== Step5: Aggregate Statistics ======================
inc_mean = mean(time_inc, 2);
inc_std = std(time_inc, 0, 2);
growth_factor = inc_mean ./ inc_mean(1);

%% ====================== Step6: Console Output Table ======================
fprintf('\n================================================================================\n');
fprintf('           KNN INCREMENTAL COST (k-dependent operations only, ms)\n');
fprintf('  k   Mean(ms)   Std(ms)   Extract(ms)   Graph(ms)   Stat(ms)   Power\n');
fprintf('--------------------------------------------------------------------------------\n');
for ki = 1:nk
    fprintf('  %2d   %8.2f    %7.2f     %8.2f      %8.2f    %8.2f   %6.3f\n', ...
        cfg.k_list(ki), inc_mean(ki), inc_std(ki), ...
        time_extract(ki), time_graph(ki), time_stat(ki), cfg.power_d5(ki));
end
fprintf('================================================================================\n');
fprintf('Fixed global sort cost (excluded): %.2f ms\n', mean_sort_ms);

fprintf('\n=== Growth Rate (vs k=1) ===\n');
fprintf('--------------------------------------------------------------------------------\n');
fprintf('  k    Mean Inc(ms)    Growth Factor\n');
fprintf('--------------------------------------------------------------------------------\n');
for ki = 1:nk
    fprintf('  %2d     %8.2f        %8.2fx\n', cfg.k_list(ki), inc_mean(ki), growth_factor(ki));
end
fprintf('--------------------------------------------------------------------------------\n');

%% ====================== Step7: Plot Visualization ======================
figure('Position', [100, 100, 1200, 400]);
ks = cfg.k_list;

subplot(1,3,1);
errorbar(ks, inc_mean, inc_std, 'b-o', 'LineWidth',2, 'MarkerSize',8, 'MarkerFaceColor','b');
hold on;
p_coeff = polyfit(ks', inc_mean, 1);
k_fine = linspace(1,10,100);
t_fit = polyval(p_coeff, k_fine);
plot(k_fine, t_fit, 'r--', 'LineWidth',1.5);
xlabel('$k$','Interpreter','latex');
ylabel('Incremental Cost (ms)','Interpreter','latex');
title(sprintf('$t = %.4f k + %.4f$ ms', p_coeff(1), p_coeff(2)), 'Interpreter','latex');
legend('Measured','Linear Fit','Location','northwest');
grid on; xlim([0.5,10.5]);

subplot(1,3,2);
bar(ks, [time_extract, time_graph, time_stat], 'stacked');
xlabel('$k$','Interpreter','latex');
ylabel('Component Cost (ms)','Interpreter','latex');
title('Component-wise Breakdown','Interpreter','latex');
legend('Extract','Sparse Graph','Statistic','Location','northwest');
grid on;

subplot(1,3,3);
bar(ks, growth_factor, 'FaceColor',[0.2 0.6 0.8]);
hold on;
plot(ks, ks, 'r--','LineWidth',2);
xlabel('$k$','Interpreter','latex');
ylabel('Growth Factor','Interpreter','latex');
title('Growth vs Ideal Linear $O(k)$','Interpreter','latex');
legend('Measured Growth','Ideal Linear','Location','northwest');
grid on;

sgtitle(sprintf('KNN Incremental Computational Cost ($d=%d, M=%d$)', cfg.d, cfg.n_test*2), 'Interpreter','latex');

%% ====================== Step8: Export CSV Result ======================
result_table = table(...
    ks', inc_mean, inc_std, time_extract, time_graph, time_stat, cfg.power_d5, ...
    'VariableNames', ...
    {'k','Incremental_Mean_ms','Incremental_Std_ms','Extract_ms','Graph_ms','Stat_ms','Power_d5'});
writetable(result_table, 'knn_incremental_cost_optimized.csv');
fprintf('\nAll results exported to knn_incremental_cost_optimized.csv\n');

%% ====================== Local Functions (End of Script) ======================
function Z = generate_split_data(cfg)
    X = mvnrnd(cfg.mu0, cfg.Sigma0, cfg.N_raw);
    X1 = X(1:cfg.n_train, :);
    X2 = X(cfg.n_train+1:end, :);
    mu_hat = mean(X1, 1);
    Y = mvnrnd(mu_hat, cfg.Sigma0, cfg.n_test);
    Z = [X2; Y];
end

function [L, E_L, Var_L, a] = calc_knn_stats(idx, cfg, k, M)
    n1 = cfg.n1;
    n2 = cfg.n2;

    nn_idx = idx(:, 2:k+1);
    row_vec = (1:M)';
    row_idx = repmat(row_vec, 1, k);

    len_row = numel(row_idx);
    len_nn = numel(nn_idx);
    if len_row ~= len_nn
        error('Dimension mismatch: row_idx(%d) ~= nn_idx(%d), k=%d, M=%d', len_row, len_nn, k, M);
    end

    a = sparse(row_idx(:), nn_idx(:), 1, M, M);

    sample_type = [ones(n2,1); 2*ones(n1,1)];
    [i_idx, j_idx, ~] = find(a);
    same_sample = (sample_type(i_idx) == sample_type(j_idx));
    L = sum(same_sample);

    d_in = sum(a, 1);
    c_n = sum((d_in - k).^2) / (M * k);
    v_n = sum(sum(a .* a')) / (M * k);

    m = (n1*(n1-1) + n2*(n2-1)) / (M - 1);
    q = 4*(n1-1)*(n2-1) / ((M-2)*(M-3));
    E_L = k * m;
    Var_L = k * (n1*n2/(M-1)) * ...
        (q * (1 + v_n - 2*k/(M-1)) + (1 - q) * c_n);
end
