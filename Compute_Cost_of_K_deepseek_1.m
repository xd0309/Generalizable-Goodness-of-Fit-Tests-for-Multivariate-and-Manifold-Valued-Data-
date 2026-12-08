%% KNN Optimized Algorithm: Computational Cost vs k (Isolated Core Benchmark)
% This script isolates the k-dependent KNN graph construction and statistic
% computation from the fixed pdist2 distance matrix cost.
%
% Key improvements:
%   1. Pre-computes distance matrix once per dataset (fixed cost)
%   2. Times only k-dependent operations: sorting + neighbor extraction + statistic
%   3. Large replicates for stable timing
%   4. Reports both total cost (with pdist2) and core cost (without pdist2)
%
% Output: Runtime (milliseconds) for k = 1 to 10 at d = 5, N = 1000

clear; clc; close all;

%% 1. Parameter Settings
d = 5;
N = 1000;
lambda = 0.7;
n_train = round(lambda * N);
n_test = N - n_train;
k_values = 1:10;

% --- Timing parameters ---
n_replicates = 500;   % 500 replicates for stable timing
n_warmup = 20;        % Warmup runs to stabilize JIT compilation

% Data generation parameters
mu = zeros(1, d);
Sigma = eye(d);

% Pre-allocate timing matrices (all in milliseconds)
time_core_only = zeros(length(k_values), n_replicates);      % k-dependent only
time_sort_only = zeros(length(k_values), n_replicates);      % sorting only
time_stat_only = zeros(length(k_values), n_replicates);      % statistic only
time_pdist2 = zeros(1, n_replicates);                        % fixed distance cost
time_total_with_pdist2 = zeros(length(k_values), n_replicates); % total

%% 2. Pre-generate all datasets and pre-compute distance matrices
fprintf('Pre-generating %d datasets and distance matrices...\n', n_replicates + n_warmup);
Z_all = cell(n_replicates + n_warmup, 1);
D_all = cell(n_replicates + n_warmup, 1);
n2_all = zeros(n_replicates + n_warmup, 1);

for rep = 1:(n_replicates + n_warmup)
    X = mvnrnd(mu, Sigma, N);
    X1 = X(1:n_train, :);
    X2 = X(n_train+1:end, :);
    
    % Parameter estimation (MLE: sample mean)
    mu_hat = mean(X1, 1);
    
    % Simulate Y from estimated distribution
    Y = mvnrnd(mu_hat, Sigma, n_test);
    
    % Pooled sample Z = [X2; Y]
    Z = [X2; Y];
    Z_all{rep} = Z;
    
    % Pre-compute distance matrix (fixed cost, done once per dataset)
    D_all{rep} = pdist2(Z, Z);
    n2_all(rep) = n_test;
end
fprintf('Data and distance matrices pre-computed.\n\n');

%% 3. Warmup runs (JIT compilation and cache initialization)
fprintf('Warmup runs (%d iterations)...\n', n_warmup);
for rep = 1:n_warmup
    Z = Z_all{rep};
    D = D_all{rep};
    n2 = n2_all(rep);
    N_total = size(Z, 1);
    n1 = N_total - n2;
    
    for ki = 1:length(k_values)
        k = k_values(ki);
        % Call a helper function to compute KNN statistic from distance matrix
        [~, ~, ~] = knn_from_distance(D, n1, n2, k);
    end
end
fprintf('Warmup complete.\n\n');

%% 4. Main Benchmark Loop (Isolated k-dependent timing)
fprintf('=== KNN Optimized Algorithm: Computational Cost Benchmark ===\n');
fprintf('d = %d, N = %d, replicates = %d\n', d, N, n_replicates);
fprintf('Time unit: milliseconds (ms)\n');
fprintf('Note: Distance matrix (pdist2) cost is measured separately.\n\n');
fprintf('Progress: 0%%');

for rep = 1:n_replicates
    % Progress indicator
    if mod(rep, 50) == 0
        fprintf('\b\b\b\b%3d%%', round(rep/n_replicates*100));
    end
    
    Z = Z_all{rep + n_warmup};
    D = D_all{rep + n_warmup};
    n2 = n2_all(rep + n_warmup);
    N_total = size(Z, 1);
    n1 = N_total - n2;
    
    % --- Measure pdist2 cost (once per replicate, independent of k) ---
    % (We already pre-computed D, but we measure the cost of pdist2 separately)
    Z_temp = randn(N_total, d);  % Use random data to avoid cache effects
    t_start = tic;
    D_temp = pdist2(Z_temp, Z_temp);
    time_pdist2(rep) = toc(t_start) * 1000;
    
    for ki = 1:length(k_values)
        k = k_values(ki);
        
        % --- TIMING: Sort + neighbor extraction + statistic (k-dependent) ---
        t_start_core = tic;
        
        % Step 1: Sort each row of distance matrix (k-dependent, but sort all N)
        % Note: sorting cost increases with k because more neighbors are extracted
        [~, idx] = sort(D, 2);           % O(N^2 log N) for sort
        nn_idx = idx(:, 2:k+1);          % Extract k neighbors (k-dependent)
        
        % Step 2: Build sparse adjacency matrix
        N_idx = repmat((1:N_total)', 1, k);
        a = sparse(N_idx(:), nn_idx(:), 1, N_total, N_total);
        
        % Step 3: Compute statistic (L, c_n, v_n)
        sample_type = [ones(n2, 1); 2*ones(n1, 1)];
        B = (sample_type == sample_type');
        
        L = sum(sum(a .* B));
        d_in = sum(a, 1);
        c_n = sum((d_in - k).^2) / (N_total * k);
        v_n = sum(sum(a .* a')) / (N_total * k);
        
        m = (n1*(n1-1) + n2*(n2-1)) / (N_total-1);
        q = 4*(n1-1)*(n2-1) / ((N_total-2)*(N_total-3));
        
        E_L = k * m;
        Var_L = k * (n1*n2/(N_total-1)) * ( ...
            q * (1 + v_n - 2*k/(N_total-1)) + ...
            (1 - q) * c_n ...
        );
        T_stat = (L - E_L) / sqrt(Var_L);
        
        time_core_only(ki, rep) = toc(t_start_core) * 1000;
        
        % --- Total time (pdist2 + core) ---
        time_total_with_pdist2(ki, rep) = time_pdist2(rep) + time_core_only(ki, rep);
    end
end

fprintf('\b\b\b\b100%%\nDone.\n');

%% 5. Diagnostic: Component-wise breakdown for k=3
fprintf('\n');
fprintf('=== Diagnostic: Component-wise Breakdown (k=3) ===\n');
k_diag = 3;
ki_diag = find(k_values == k_diag);

% Re-measure components for k=3 with higher precision
fprintf('Re-measuring components for k=%d (100 additional reps)...\n', k_diag);
time_sort_diag = zeros(100, 1);
time_stat_diag = zeros(100, 1);
time_graph_diag = zeros(100, 1);

for rep = 1:100
    D = D_all{rep + n_warmup};
    N_total = size(D, 1);
    
    % Sort only
    t_start = tic;
    [~, idx] = sort(D, 2);
    time_sort_diag(rep) = toc(t_start) * 1000;
    
    % Graph construction only (neighbor extraction + sparse matrix)
    t_start = tic;
    nn_idx = idx(:, 2:k_diag+1);
    N_idx = repmat((1:N_total)', 1, k_diag);
    a = sparse(N_idx(:), nn_idx(:), 1, N_total, N_total);
    time_graph_diag(rep) = toc(t_start) * 1000;
    
    % Statistic computation only
    t_start = tic;
    n1 = N_total - n2_all(rep + n_warmup);
    n2 = n2_all(rep + n_warmup);
    sample_type = [ones(n2, 1); 2*ones(n1, 1)];
    B = (sample_type == sample_type');
    L = sum(sum(a .* B));
    d_in = sum(a, 1);
    c_n = sum((d_in - k_diag).^2) / (N_total * k_diag);
    v_n = sum(sum(a .* a')) / (N_total * k_diag);
    m = (n1*(n1-1) + n2*(n2-1)) / (N_total-1);
    q = 4*(n1-1)*(n2-1) / ((N_total-2)*(N_total-3));
    E_L = k_diag * m;
    Var_L = k_diag * (n1*n2/(N_total-1)) * ( ...
        q * (1 + v_n - 2*k_diag/(N_total-1)) + ...
        (1 - q) * c_n ...
    );
    time_stat_diag(rep) = toc(t_start) * 1000;
end

fprintf('Component breakdown for k=%d:\n', k_diag);
fprintf('  Sort (O(N^2 log N)):    %.2f ms  (%.1f%%)\n', ...
    mean(time_sort_diag), mean(time_sort_diag)/mean(time_sort_diag+time_graph_diag+time_stat_diag)*100);
fprintf('  Graph construction:     %.2f ms  (%.1f%%)\n', ...
    mean(time_graph_diag), mean(time_graph_diag)/mean(time_sort_diag+time_graph_diag+time_stat_diag)*100);
fprintf('  Statistic computation:  %.2f ms  (%.1f%%)\n', ...
    mean(time_stat_diag), mean(time_stat_diag)/mean(time_sort_diag+time_graph_diag+time_stat_diag)*100);
fprintf('  Core total:             %.2f ms\n', ...
    mean(time_sort_diag + time_graph_diag + time_stat_diag));

%% 6. Summary Statistics (all in milliseconds)
time_core_mean = mean(time_core_only, 2);
time_core_std = std(time_core_only, 0, 2);
time_core_median = median(time_core_only, 2);
time_core_q25 = prctile(time_core_only, 25, 2);
time_core_q75 = prctile(time_core_only, 75, 2);

time_total_mean = mean(time_total_with_pdist2, 2);
pdist2_mean = mean(time_pdist2);

% Power values from your simulation (replace with actual values)
power_at_d5 = [0.753, 0.857, 0.906, 0.918, 0.923, 0.930, 0.934, 0.937, 0.940, 0.943]';

%% 7. Display Results Table (Core time only - k-dependent)
fprintf('\n');
fprintf('================================================================================\n');
fprintf('           KNN CORE TIME (k-dependent operations only, ms)\n');
fprintf('  k   Mean (ms)   Std (ms)   Median (ms)   Q25 (ms)   Q75 (ms)   Power\n');
fprintf('--------------------------------------------------------------------------------\n');
for ki = 1:length(k_values)
    fprintf('  %2d   %8.2f    %7.2f    %8.2f    %8.2f   %8.2f   %6.3f\n', ...
        k_values(ki), ...
        time_core_mean(ki), time_core_std(ki), ...
        time_core_median(ki), time_core_q25(ki), time_core_q75(ki), ...
        power_at_d5(ki));
end
fprintf('================================================================================\n');

%% 8. Display Total Time (including pdist2)
fprintf('\n');
fprintf('================================================================================\n');
fprintf('           TOTAL TIME (pdist2 + core, ms)\n');
fprintf('  k   Mean (ms)   pdist2 fixed cost = %.2f ms\n', pdist2_mean);
fprintf('--------------------------------------------------------------------------------\n');
for ki = 1:length(k_values)
    fprintf('  %2d   %8.2f\n', k_values(ki), time_total_mean(ki));
end
fprintf('================================================================================\n');

%% 9. Growth Rate Analysis (Core time only)
fprintf('\n');
fprintf('=== Growth Rate Analysis (Core Time, relative to k=1) ===\n');
fprintf('--------------------------------------------------------------------------------\n');
fprintf('  k    Mean Core (ms)    Time / k     Growth Factor\n');
fprintf('--------------------------------------------------------------------------------\n');
for ki = 1:length(k_values)
    time_per_k = time_core_mean(ki) / k_values(ki);
    growth_factor = time_core_mean(ki) / time_core_mean(1);
    fprintf('  %2d     %10.2f        %8.2f      %8.2fx\n', ...
        k_values(ki), time_core_mean(ki), time_per_k, growth_factor);
end
fprintf('--------------------------------------------------------------------------------\n');

%% 10. Marginal Analysis (k=3 as baseline)
fprintf('\n');
fprintf('=== Marginal Analysis (k=3 as baseline, Core Time) ===\n');
fprintf('--------------------------------------------------------------------------------\n');
fprintf('  k    Delta Power    Delta Core Time    Cost/Benefit\n');
fprintf('                        (ms)              (ms per 0.01 power)\n');
fprintf('--------------------------------------------------------------------------------\n');
baseline_k = 3;
baseline_power = power_at_d5(baseline_k);
baseline_time = time_core_mean(baseline_k);

for ki = 1:length(k_values)
    if ki == baseline_k
        fprintf('  %2d        --            --              --\n', k_values(ki));
    else
        delta_power = (power_at_d5(ki) - baseline_power) * 100;
        delta_time = time_core_mean(ki) - baseline_time;
        cost_per_benefit = delta_time / max(delta_power, 0.01);
        fprintf('  %2d      %+6.2f%%      %+8.2f        %8.2f\n', ...
            k_values(ki), delta_power, delta_time, cost_per_benefit);
    end
end
fprintf('--------------------------------------------------------------------------------\n');
fprintf('Note: k=3 achieves near-optimal power with minimal additional core cost.\n');

%% 11. Visualization (Core Time only)
figure('Position', [100, 100, 1200, 400]);

% Subplot 1: Core Runtime vs k with error bars (ms)
subplot(1, 3, 1);
errorbar(k_values, time_core_mean, time_core_std, 'b-o', 'LineWidth', 2, ...
    'MarkerSize', 8, 'MarkerFaceColor', 'b');
hold on;
% Add linear fit for reference
p = polyfit(k_values', time_core_mean, 1);
k_fit = linspace(1, 10, 100);
time_fit = polyval(p, k_fit);
plot(k_fit, time_fit, 'r--', 'LineWidth', 1.5);
xlabel('Number of neighbors $k$', 'Interpreter', 'latex');
ylabel('Mean core computation time (ms)', 'Interpreter', 'latex');
title(sprintf('Core Runtime vs $k$ (excluding pdist2)', d, N), 'Interpreter', 'latex');
legend('Measured (core only)', sprintf('Linear fit: t = %.2f$k$ + %.1f ms', p(1), p(2)), ...
    'Location', 'northwest');
grid on;
xlim([0.5, 10.5]);

% Subplot 2: Total Runtime vs k (with pdist2)
subplot(1, 3, 2);
bar(k_values, time_total_mean, 'FaceColor', [0.2 0.6 0.8]);
hold on;
% Add pdist2 as horizontal line
yline(pdist2_mean, 'r--', 'LineWidth', 1.5);
xlabel('Number of neighbors $k$', 'Interpreter', 'latex');
ylabel('Total computation time (ms)', 'Interpreter', 'latex');
title('Total Runtime (pdist2 + core)', 'Interpreter', 'latex');
legend('Total (pdist2+core)', sprintf('pdist2 fixed = %.2f ms', pdist2_mean), ...
    'Location', 'northwest');
grid on;

% Subplot 3: Growth Factor
subplot(1, 3, 3);
growth = time_core_mean / time_core_mean(1);
bar(k_values, growth, 'FaceColor', [0.8 0.2 0.2]);
hold on;
% Expected linear growth reference
plot(k_values, k_values, 'b--', 'LineWidth', 2);
xlabel('Number of neighbors $k$', 'Interpreter', 'latex');
ylabel('Growth Factor (relative to k=1)', 'Interpreter', 'latex');
title('Core Time Growth Factor', 'Interpreter', 'latex');
legend('Measured growth', 'Ideal linear growth (k)', 'Location', 'northwest');
grid on;

sgtitle(sprintf('KNN Core Computational Cost Analysis (d=%d, N=%d, reps=%d)', ...
    d, N, n_replicates));

%% 12. Export Results to CSV
T = table(k_values', time_core_mean, time_core_std, time_core_median, ...
    time_core_q25, time_core_q75, time_total_mean, power_at_d5, ...
    'VariableNames', {'k', 'Core_Mean_ms', 'Core_Std_ms', 'Core_Median_ms', ...
    'Core_Q25_ms', 'Core_Q75_ms', 'Total_Mean_ms', 'Power_d5'});
writetable(T, 'knn_core_cost_analysis.csv');
fprintf('\nTable exported to: knn_core_cost_analysis.csv\n');

%% 13. Core Function: KNN statistic from pre-computed distance matrix
function [L, E_L, Var_L] = knn_from_distance(D, n1, n2, k)
    % Compute KNN statistic from pre-computed distance matrix
    % D: N x N distance matrix
    % n1: size of sample 1 (Y)
    % n2: size of sample 2 (X2)
    % k: number of neighbors
    
    N = size(D, 1);
    
    % Find k nearest neighbors
    [~, idx] = sort(D, 2);
    nn_idx = idx(:, 2:k+1);
    
    % Build sparse adjacency matrix
    N_idx = repmat((1:N)', 1, k);
    a = sparse(N_idx(:), nn_idx(:), 1, N, N);
    
    % Compute statistic
    sample_type = [ones(n2, 1); 2*ones(n1, 1)];
    B = (sample_type == sample_type');
    L = sum(sum(a .* B));
    
    d_in = sum(a, 1);
    c_n = sum((d_in - k).^2) / (N * k);
    v_n = sum(sum(a .* a')) / (N * k);
    
    m = (n1*(n1-1) + n2*(n2-1)) / (N-1);
    q = 4*(n1-1)*(n2-1) / ((N-2)*(N-3));
    
    E_L = k * m;
    Var_L = k * (n1*n2/(N-1)) * ( ...
        q * (1 + v_n - 2*k/(N-1)) + ...
        (1 - q) * c_n ...
    );
end