%% KNN Incremental Cost Benchmark (Simplified & Robust)
% This version generates data inside the loop to avoid index mismatch issues.

clear; clc; close all;

%% 1. Parameter Settings
d = 5;
N = 1000;
lambda = 0.7;
n_train = round(lambda * N);
n_test = N - n_train;
k_values = 1:10;

n_replicates = 1000;
n_warmup = 50;

mu = zeros(1, d);
Sigma = eye(d);

% Pre-allocate
time_incremental = zeros(length(k_values), n_replicates);
time_sort_fixed = zeros(1, n_replicates);

%% 2. Measure fixed sort cost separately (for reference)
fprintf('Measuring fixed sort(D,2) cost...\n');
for rep = 1:n_replicates
    Z = randn(N, d);
    t_start = tic;
    D = pdist2(Z, Z);
    [~, ~] = sort(D, 2);
    time_sort_fixed(rep) = toc(t_start) * 1000;
end
fprintf('Fixed sort cost: %.2f ms\n\n', mean(time_sort_fixed));

%% 3. Warmup runs
fprintf('Warmup runs (%d iterations)...\n', n_warmup);
for rep = 1:n_warmup
    % Generate data
    X = mvnrnd(mu, Sigma, N);
    X1 = X(1:n_train, :);
    X2 = X(n_train+1:end, :);
    mu_hat = mean(X1, 1);
    Y = mvnrnd(mu_hat, Sigma, n_test);
    Z = [X2; Y];
    
    N_total = size(Z, 1);
    n2 = n_test;
    n1 = N_total - n2;
    
    D = pdist2(Z, Z);
    [~, idx] = sort(D, 2);
    
    for ki = 1:length(k_values)
        k = k_values(ki);
        [~, ~, ~] = knn_incremental_from_idx(idx, n1, n2, k);
    end
end
fprintf('Warmup complete.\n\n');

%% 4. Main Benchmark Loop
fprintf('=== KNN Incremental Cost Benchmark ===\n');
fprintf('d = %d, N = %d, replicates = %d\n', d, N, n_replicates);
fprintf('Time unit: ms (k-dependent operations only)\n');
fprintf('Note: sort(D,2) cost is EXCLUDED (fixed at %.2f ms).\n\n', mean(time_sort_fixed));
fprintf('Progress: 0%%');

for rep = 1:n_replicates
    if mod(rep, 100) == 0
        fprintf('\b\b\b\b%3d%%', round(rep/n_replicates*100));
    end
    
    % Generate fresh data for each replicate
    X = mvnrnd(mu, Sigma, N);
    X1 = X(1:n_train, :);
    X2 = X(n_train+1:end, :);
    mu_hat = mean(X1, 1);
    Y = mvnrnd(mu_hat, Sigma, n_test);
    Z = [X2; Y];
    
    N_total = size(Z, 1);
    n2 = n_test;
    n1 = N_total - n2;
    
    % Compute distance matrix and sort (this cost is fixed, but we do it once)
    D = pdist2(Z, Z);
    [~, idx] = sort(D, 2);
    
    for ki = 1:length(k_values)
        k = k_values(ki);
        
        t_start_inc = tic;
        
        % --- k-dependent operations only ---
        nn_idx = idx(:, 2:k+1);
        row_idx = repmat((1:N_total)', 1, k);
        a = sparse(row_idx(:), nn_idx(:), 1, N_total, N_total);
        
        % Compute L using find
        sample_type = [ones(n2, 1); 2*ones(n1, 1)];
        [i_idx, j_idx, ~] = find(a);
        same_sample = (sample_type(i_idx) == sample_type(j_idx));
        L = sum(same_sample);
        
        % Compute statistics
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
        
        time_incremental(ki, rep) = toc(t_start_inc) * 1000;
    end
end

fprintf('\b\b\b\b100%%\nDone.\n');

%% 5. Component-wise breakdown (isolated components)
fprintf('\n=== Component-wise Breakdown ===\n');

% Use the last dataset for component breakdown
X = mvnrnd(mu, Sigma, N);
X1 = X(1:n_train, :);
X2 = X(n_train+1:end, :);
mu_hat = mean(X1, 1);
Y = mvnrnd(mu_hat, Sigma, n_test);
Z = [X2; Y];
N_total = size(Z, 1);
n2 = n_test;
n1 = N_total - n2;
D = pdist2(Z, Z);
[~, idx] = sort(D, 2);

time_extract_only = zeros(length(k_values), 1);
time_graph_only = zeros(length(k_values), 1);
time_stat_only = zeros(length(k_values), 1);

for ki = 1:length(k_values)
    k = k_values(ki);
    
    % Extract only
    t_start = tic;
    for rep = 1:100
        nn_idx = idx(:, 2:k+1);
    end
    time_extract_only(ki) = (toc(t_start) / 100) * 1000;
    
    % Graph only
    t_start = tic;
    for rep = 1:100
        row_idx = repmat((1:N_total)', 1, k);
        a = sparse(row_idx(:), nn_idx(:), 1, N_total, N_total);
    end
    time_graph_only(ki) = (toc(t_start) / 100) * 1000;
    
    % Statistic only
    t_start = tic;
    for rep = 1:100
        sample_type = [ones(n2, 1); 2*ones(n1, 1)];
        [i_idx, j_idx, ~] = find(a);
        same_sample = (sample_type(i_idx) == sample_type(j_idx));
        L = sum(same_sample);
        d_in = sum(a, 1);
        c_n = sum((d_in - k).^2) / (N_total * k);
        v_n = sum(sum(a .* a')) / (N_total * k);
        m = (n1*(n1-1) + n2*(n2-1)) / (N_total-1);
        q = 4*(n1-1)*(n2-1) / ((N_total-2)*(N_total-3));
        E_L = k * m;
        Var_L = k * (n1*n2/(N_total-1)) * (q * (1 + v_n - 2*k/(N_total-1)) + (1 - q) * c_n);
    end
    time_stat_only(ki) = (toc(t_start) / 100) * 1000;
end

%% 6. Summary Statistics
time_inc_mean = mean(time_incremental, 2);
time_inc_std = std(time_incremental, 0, 2);

% Power values (replace with actual values)
power_at_d5 = [0.753, 0.857, 0.906, 0.918, 0.923, 0.930, 0.934, 0.937, 0.940, 0.943]';

%% 7. Display Results
fprintf('\n');
fprintf('================================================================================\n');
fprintf('           KNN INCREMENTAL COST (k-dependent operations only, ms)\n');
fprintf('  k   Mean (ms)   Std (ms)   Extract (ms)   Graph (ms)   Stat (ms)   Power\n');
fprintf('--------------------------------------------------------------------------------\n');
for ki = 1:length(k_values)
    fprintf('  %2d   %8.2f    %7.2f     %8.2f      %8.2f    %8.2f   %6.3f\n', ...
        k_values(ki), ...
        time_inc_mean(ki), time_inc_std(ki), ...
        time_extract_only(ki), time_graph_only(ki), time_stat_only(ki), ...
        power_at_d5(ki));
end
fprintf('================================================================================\n');
fprintf('Fixed sort(D,2) cost (excluded): %.2f ms\n', mean(time_sort_fixed));

%% 8. Growth Rate Analysis
fprintf('\n');
fprintf('=== Growth Rate Analysis (relative to k=1) ===\n');
fprintf('--------------------------------------------------------------------------------\n');
fprintf('  k    Mean Inc (ms)    Growth Factor\n');
fprintf('--------------------------------------------------------------------------------\n');
for ki = 1:length(k_values)
    growth_factor = time_inc_mean(ki) / time_inc_mean(1);
    fprintf('  %2d     %8.2f        %8.2fx\n', ...
        k_values(ki), time_inc_mean(ki), growth_factor);
end
fprintf('--------------------------------------------------------------------------------\n');

%% 9. Visualization
figure('Position', [100, 100, 1200, 400]);

subplot(1, 3, 1);
errorbar(k_values, time_inc_mean, time_inc_std, 'b-o', 'LineWidth', 2, ...
    'MarkerSize', 8, 'MarkerFaceColor', 'b');
hold on;
p = polyfit(k_values', time_inc_mean, 1);
k_fit = linspace(1, 10, 100);
time_fit = polyval(p, k_fit);
plot(k_fit, time_fit, 'r--', 'LineWidth', 1.5);
xlabel('$k$', 'Interpreter', 'latex');
ylabel('Incremental cost (ms)', 'Interpreter', 'latex');
title(sprintf('$t = %.4f k + %.4f$ ms', p(1), p(2)), 'Interpreter', 'latex');
legend('Measured', 'Linear fit', 'Location', 'northwest');
grid on;
xlim([0.5, 10.5]);

subplot(1, 3, 2);
bar(k_values, [time_extract_only, time_graph_only, time_stat_only], 'stacked');
xlabel('$k$', 'Interpreter', 'latex');
ylabel('Component cost (ms)', 'Interpreter', 'latex');
title('Component-wise Breakdown', 'Interpreter', 'latex');
legend('Extract', 'Sparse', 'Statistic', 'Location', 'northwest');
grid on;

subplot(1, 3, 3);
growth = time_inc_mean / time_inc_mean(1);
bar(k_values, growth, 'FaceColor', [0.2 0.6 0.8]);
hold on;
plot(k_values, k_values, 'r--', 'LineWidth', 2);
xlabel('$k$', 'Interpreter', 'latex');
ylabel('Growth Factor', 'Interpreter', 'latex');
title('Growth vs Ideal Linear', 'Interpreter', 'latex');
legend('Measured', 'Ideal linear', 'Location', 'northwest');
grid on;

sgtitle(sprintf('KNN Incremental Cost (d=%d, N=%d)', d, N));

%% 10. Export Results
T = table(k_values', time_inc_mean, time_inc_std, time_extract_only, time_graph_only, time_stat_only, power_at_d5, ...
    'VariableNames', {'k', 'Incremental_Mean_ms', 'Incremental_Std_ms', ...
    'Extract_ms', 'Graph_ms', 'Stat_ms', 'Power_d5'});
writetable(T, 'knn_incremental_cost.csv');
fprintf('\nTable exported to: knn_incremental_cost.csv\n');

%% 11. Core Helper Function
function [L, E_L, Var_L] = knn_incremental_from_idx(idx, n1, n2, k)
    N = size(idx, 1);
    
    nn_idx = idx(:, 2:k+1);
    row_idx = repmat((1:N)', 1, k);
    a = sparse(row_idx(:), nn_idx(:), 1, N, N);
    
    sample_type = [ones(n2, 1); 2*ones(n1, 1)];
    [i_idx, j_idx, ~] = find(a);
    same_sample = (sample_type(i_idx) == sample_type(j_idx));
    L = sum(same_sample);
    
    d_in = sum(a, 1);
    c_n = sum((d_in - k).^2) / (N * k);
    v_n = sum(sum(a .* a')) / (N * k);
    
    m = (n1*(n1-1) + n2*(n2-1)) / (N-1);
    q = 4*(n1-1)*(n2-1) / ((N-2)*(N-3));
    
    E_L = k * m;
    Var_L = k * (n1*n2/(N-1)) * (q * (1 + v_n - 2*k/(N-1)) + (1 - q) * c_n);
end