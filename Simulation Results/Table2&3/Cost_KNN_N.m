%% Computational Scalability Analysis: KNN and Energy Tests (Time in ms)
% This script evaluates the runtime of both tests across different sample sizes.
% KNN: fixed d = 30 (representative of moderate dimension)
% Energy: fixed d = 50 (representative of high dimension)
%
% All times are reported in milliseconds (ms).

clear; clc; close all;

%% ============================================================
%  1. Parameter Settings
%% ============================================================

% --- Test configurations ---
N_values = [200, 500, 1000, 2000, 5000];  % Sample sizes to test

% --- Fixed dimensions for each test ---
d_knn = 30;      % KNN test: moderate dimension (d=30)
d_energy = 50;   % Energy test: high dimension (d=50)

k = 3;                                      % Fixed k (optimal from our study)
A_values = [100, 200, 500, 1000];           % Permutations for energy test

% --- Replication settings ---
n_replicates = 20;   % Number of replicates per configuration
n_warmup = 5;        % Warmup runs

% --- Hardware info (for reporting) ---
cpu_info = '8-core AMD Ryzen 7 9800X3D, 32 GB RAM';
matlab_version = version;

% --- Pre-allocation (all times in milliseconds) ---
time_knn_mean = zeros(length(N_values), 1);
time_knn_std = zeros(length(N_values), 1);

time_energy_mean = zeros(length(N_values), length(A_values));
time_energy_std = zeros(length(N_values), length(A_values));

%% ============================================================
%  2. KNN Test: Scalability with N (fixed d = 30)
%% ============================================================

fprintf('============================================================\n');
fprintf('KNN TEST SCALABILITY ANALYSIS (k = %d, d = %d)\n', k, d_knn);
fprintf('All times in milliseconds (ms)\n');
fprintf('============================================================\n');
fprintf('Hardware: %s\n', cpu_info);
fprintf('MATLAB: %s\n\n', matlab_version);

for n_idx = 1:length(N_values)
    N = N_values(n_idx);
    n1 = round(0.7 * N);
    n2 = N - n1;
    d = d_knn;
    
    fprintf('Sample size N = %d, d = %d ... ', N, d);
    
    % Warmup runs
    for rep = 1:n_warmup
        X = randn(N, d);
        X1 = X(1:n1, :);
        X2 = X(n1+1:end, :);
        mu_hat = mean(X1, 1);
        Y = mvnrnd(mu_hat, eye(d), n2);
        [~, ~, ~] = knn_test_timing(X2, Y, k);
    end
    
    % Main timing loop
    time_vals = zeros(n_replicates, 1);
    for rep = 1:n_replicates
        X = randn(N, d);
        X1 = X(1:n1, :);
        X2 = X(n1+1:end, :);
        mu_hat = mean(X1, 1);
        Y = mvnrnd(mu_hat, eye(d), n2);
        
        tic;
        [~, ~, ~] = knn_test_timing(X2, Y, k);
        time_vals(rep) = toc * 1000;
    end
    
    time_knn_mean(n_idx) = mean(time_vals);
    time_knn_std(n_idx) = std(time_vals);
    
    fprintf('%.2f ms (std: %.2f)\n', mean(time_vals), std(time_vals));
end

%% ============================================================
%  3. Energy Test: Scalability with N and A (fixed d = 50)
%% ============================================================

fprintf('\n');
fprintf('============================================================\n');
fprintf('ENERGY TEST SCALABILITY ANALYSIS (d = %d)\n', d_energy);
fprintf('All times in milliseconds (ms)\n');
fprintf('============================================================\n');

for n_idx = 1:length(N_values)
    N = N_values(n_idx);
    n1 = round(0.7 * N);
    n2 = N - n1;
    d = d_energy;
    
    fprintf('\nSample size N = %d, d = %d ...\n', N, d);
    
    for a_idx = 1:length(A_values)
        A = A_values(a_idx);
        
        % Warmup
        for rep = 1:n_warmup
            X = randn(N, d);
            X1 = X(1:n1, :);
            X2 = X(n1+1:end, :);
            mu_hat = mean(X1, 1);
            Y = mvnrnd(mu_hat, eye(d), n2);
            [~, ~] = energy_test_timing(X2, Y, A);
        end
        
        % Main timing
        time_vals = zeros(n_replicates, 1);
        for rep = 1:n_replicates
            X = randn(N, d);
            X1 = X(1:n1, :);
            X2 = X(n1+1:end, :);
            mu_hat = mean(X1, 1);
            Y = mvnrnd(mu_hat, eye(d), n2);
            
            tic;
            [~, ~] = energy_test_timing(X2, Y, A);
            time_vals(rep) = toc * 1000;
        end
        
        time_energy_mean(n_idx, a_idx) = mean(time_vals);
        time_energy_std(n_idx, a_idx) = std(time_vals);
        
        fprintf('  A = %d: %.2f ms (std: %.2f)\n', ...
            A, mean(time_vals), std(time_vals));
    end
end

%% ============================================================
%  4. Output: KNN Results Table (in ms)
%% ============================================================

fprintf('\n');
fprintf('============================================================\n');
fprintf('KNN TEST: MEAN RUNTIME (ms) by Sample Size (d = %d)\n', d_knn);
fprintf('============================================================\n');
fprintf('k = %d, replicates = %d\n', k, n_replicates);
fprintf('Hardware: %s\n\n', cpu_info);

fprintf('  N     Mean (ms)    Std (ms)\n');
fprintf('-----  ----------  ----------\n');
for n_idx = 1:length(N_values)
    fprintf('%5d  %10.2f  %10.2f\n', ...
        N_values(n_idx), time_knn_mean(n_idx), time_knn_std(n_idx));
end
fprintf('============================================================\n');

%% ============================================================
%  5. Output: Energy Results Table (in ms)
%% ============================================================

fprintf('\n');
fprintf('============================================================\n');
fprintf('ENERGY TEST: MEAN RUNTIME (ms) by Sample Size (d = %d)\n', d_energy);
fprintf('============================================================\n');
fprintf('replicates = %d\n', n_replicates);
fprintf('Hardware: %s\n\n', cpu_info);

fprintf('  N     A=100       A=200       A=500       A=1000\n');
fprintf('-----  ----------  ----------  ----------  ----------\n');
for n_idx = 1:length(N_values)
    fprintf('%5d  ', N_values(n_idx));
    for a_idx = 1:length(A_values)
        fprintf('%10.2f  ', time_energy_mean(n_idx, a_idx));
    end
    fprintf('\n');
end
fprintf('============================================================\n');

%% ============================================================
%  6. Feasibility Classification (KNN, based on ms)
%% ============================================================

fprintf('\n');
fprintf('============================================================\n');
fprintf('KNN TEST: FEASIBILITY BOUNDARIES (d = %d)\n', d_knn);
fprintf('============================================================\n');
fprintf('Criteria: \n');
fprintf('  - "Fast": < 1000 ms (< 1 second)\n');
fprintf('  - "Feasible": 1000 - 60000 ms (1 - 60 seconds)\n');
fprintf('  - "Slow": 60000 - 300000 ms (60 - 300 seconds)\n');
fprintf('  - "Impractical": > 300000 ms (> 300 seconds)\n\n');

fprintf('  N     Status\n');
fprintf('-----  ----------\n');
for n_idx = 1:length(N_values)
    t = time_knn_mean(n_idx);
    if t < 1000
        status = 'Fast';
    elseif t < 60000
        status = 'Feasible';
    elseif t < 300000
        status = 'Slow';
    else
        status = 'N/A';
    end
    fprintf('%5d  %s\n', N_values(n_idx), status);
end
fprintf('============================================================\n');

%% ============================================================
%  7. Visualization: Figure 1 - KNN (d=30)
%% ============================================================

figure('Position', [100, 100, 800, 600]);

% --- KNN: Runtime vs N (d=30) ---
subplot(1, 1, 1);
errorbar(N_values, time_knn_mean, time_knn_std, 'b-o', ...
    'LineWidth', 2, 'MarkerSize', 10, 'MarkerFaceColor', 'b', ...
    'CapSize', 8);
hold on;

% Add linear fit for reference
p = polyfit(log10(N_values), time_knn_mean, 1);
N_fit = logspace(log10(N_values(1)), log10(N_values(end)), 100);
time_fit = p(1) * log10(N_fit) + p(2);
plot(N_fit, time_fit, 'r--', 'LineWidth', 1.5);

xlabel('Sample Size N', 'FontSize', 12);
ylabel('Runtime (ms)', 'FontSize', 12);
title(sprintf('KNN Test: Runtime vs Sample Size (k=%d, d=%d)', k, d_knn), 'FontSize', 14);
legend('Measured (mean ± std)', sprintf('Power fit: t ∝ N^{%.2f}', p(1)), ...
    'Location', 'northwest');
grid on;
set(gca, 'XScale', 'log');
set(gca, 'YScale', 'log');
xlim([N_values(1)*0.8, N_values(end)*1.2]);

% Annotate feasibility thresholds
yline(1000, '--g', 'LineWidth', 1.5);
yline(60000, '--r', 'LineWidth', 1.5);
text(N_values(end)*0.9, 1000*1.5, 'Fast (<1s)', 'Color', 'g', 'FontSize', 10);
text(N_values(end)*0.9, 60000*1.5, 'Feasible (<60s)', 'Color', 'r', 'FontSize', 10);

% Display feasibility on plot
for n_idx = 1:length(N_values)
    t = time_knn_mean(n_idx);
    if t < 1000
        status = 'Fast';
    elseif t < 60000
        status = 'Feasible';
    else
        status = 'Slow';
    end
    text(N_values(n_idx)*0.9, time_knn_mean(n_idx)*1.4, status, ...
        'FontSize', 9, 'HorizontalAlignment', 'center');
end

sgtitle('Computational Scalability: KNN Test (d=30)', 'FontSize', 14);

% Save figure
saveas(gcf, 'knn_scalability_d30.png');

%% ============================================================
%  8. Visualization: Figure 2 - Energy (d=50)
%% ============================================================

figure('Position', [100, 100, 800, 600]);

% --- Energy: Runtime vs N for different A (d=50) ---
colors = lines(length(A_values));
hold on;
for a_idx = 1:length(A_values)
    errorbar(N_values, time_energy_mean(:, a_idx), time_energy_std(:, a_idx), ...
        'o-', 'Color', colors(a_idx,:), 'LineWidth', 2, ...
        'MarkerSize', 8, 'MarkerFaceColor', colors(a_idx,:), ...
        'CapSize', 8);
end
xlabel('Sample Size N', 'FontSize', 12);
ylabel('Runtime (ms)', 'FontSize', 12);
title(sprintf('Energy Test: Runtime vs Sample Size (d=%d)', d_energy), 'FontSize', 14);
legend(arrayfun(@(a) sprintf('A=%d', a), A_values, 'UniformOutput', false), ...
    'Location', 'northwest');
grid on;
set(gca, 'XScale', 'log');
set(gca, 'YScale', 'log');
xlim([N_values(1)*0.8, N_values(end)*1.2]);

% Annotate feasibility thresholds
yline(1000, '--g', 'LineWidth', 1.5);
yline(60000, '--r', 'LineWidth', 1.5);
text(N_values(end)*0.9, 1000*1.5, 'Fast (<1s)', 'Color', 'g', 'FontSize', 10);
text(N_values(end)*0.9, 60000*1.5, 'Feasible (<60s)', 'Color', 'r', 'FontSize', 10);

% Display recommended A for each N
fprintf('\n');
fprintf('============================================================\n');
fprintf('ENERGY TEST: RECOMMENDED A FOR EACH N\n');
fprintf('============================================================\n');
fprintf('Criteria: choose largest A such that runtime < 60s\n\n');
fprintf('  N     Recommended A    Runtime (ms)    Status\n');
fprintf('-----  --------------  --------------  ----------\n');
for n_idx = 1:length(N_values)
    % Find largest A with runtime < 60000 ms
    idx = find(time_energy_mean(n_idx, :) < 60000, 1, 'last');
    if ~isempty(idx)
        rec_A = A_values(idx);
        rec_time = time_energy_mean(n_idx, idx);
        status = 'OK';
    else
        rec_A = A_values(1);
        rec_time = time_energy_mean(n_idx, 1);
        status = 'Slow';
    end
    fprintf('%5d  %14d  %14.2f  %10s\n', ...
        N_values(n_idx), rec_A, rec_time, status);
end
fprintf('============================================================\n');

sgtitle('Computational Scalability: Energy Test (d=50)', 'FontSize', 14);

% Save figure
saveas(gcf, 'energy_scalability_d50.png');

%% ============================================================
%  9. Export Results to CSV
%% ============================================================

% KNN table
T_knn = table(N_values', time_knn_mean, time_knn_std, ...
    'VariableNames', {'N', 'Mean_Time_ms', 'Std_Time_ms'});
writetable(T_knn, 'knn_scalability_d30_ms.csv');
fprintf('\nKNN results exported to: knn_scalability_d30_ms.csv\n');

% Energy table
T_energy = array2table(time_energy_mean, ...
    'VariableNames', arrayfun(@(a) sprintf('A_%d_ms', a), A_values, 'UniformOutput', false));
T_energy.N = N_values';
T_energy = movevars(T_energy, 'N', 'Before', 1);
writetable(T_energy, 'energy_scalability_d50_ms.csv');
fprintf('Energy results exported to: energy_scalability_d50_ms.csv\n');

%% ============================================================
%  10. Summary Recommendations (for manuscript)
%% ============================================================

fprintf('\n');
fprintf('============================================================\n');
fprintf('PRACTICAL RECOMMENDATIONS\n');
fprintf('============================================================\n');
fprintf('Based on the hardware configuration (%s):\n\n', cpu_info);

fprintf('KNN TEST (d = %d):\n', d_knn);
fprintf('  - Fast (< 1 s): N <= ');
fast_idx = find(time_knn_mean < 1000, 1, 'last');
if ~isempty(fast_idx)
    fprintf('%d\n', N_values(fast_idx));
else
    fprintf('N/A\n');
end
fprintf('  - Feasible (< 60 s): N <= ');
feasible_idx = find(time_knn_mean < 60000, 1, 'last');
if ~isempty(feasible_idx)
    fprintf('%d\n', N_values(feasible_idx));
else
    fprintf('N/A\n');
end

fprintf('\nENERGY TEST (d = %d):\n', d_energy);
fprintf('  - Recommended A for each N (to keep runtime < 60s):\n');
for n_idx = 1:length(N_values)
    idx = find(time_energy_mean(n_idx, :) < 60000, 1, 'last');
    if ~isempty(idx)
        rec_A = A_values(idx);
        rec_time = time_energy_mean(n_idx, idx);
        fprintf('      N = %d: A = %d (%.2f ms)\n', N_values(n_idx), rec_A, rec_time);
    else
        fprintf('      N = %d: even A = %d exceeds 60s (%.2f ms)\n', ...
            N_values(n_idx), A_values(1), time_energy_mean(n_idx, 1));
    end
end

fprintf('\nRECOMMENDED PRACTICAL BOUNDS:\n');
fprintf('  - KNN (d=30): N <= %d (under 60s)\n', N_values(find(time_knn_mean < 60000, 1, 'last')));
fprintf('  - KNN (d=30): N <= %d (under 1s)\n', N_values(find(time_knn_mean < 1000, 1, 'last')));
fprintf('  - Energy (d=50): use A=500 for N <= 1000, A=200 for N <= 2000\n');
fprintf('============================================================\n');

