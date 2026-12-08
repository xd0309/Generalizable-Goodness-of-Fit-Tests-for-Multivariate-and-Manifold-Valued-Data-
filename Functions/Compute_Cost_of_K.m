%% KNN Test Power Benchmark with Timing Analysis - Multi-Dimensional
% This script computes power and runtime for different k values and dimensions.
% Records timing breakdown: Data Generation, Parameter Estimation, Statistic.
% All times are reported in milliseconds (ms).
%
% Output: Summary tables for each dimension, plus aggregated comparison.

clear;
clc;

% 设置并行池（如果尚未启动）
if isempty(gcp('nocreate'))
    parpool; % 启动默认并行池
end

%% ============================================================
%  参数设置
%% ============================================================

alpha = 0.05;
N = 200;
lambda = 0.7;
n = round(lambda * N);
m = N - n;
B = 1000;          % Bootstrap replicates for power estimation
A = 1000;          % Permutation replicates
k_values = 1:1:10;

% --- 要测试的维度列表 ---
dimensions = [5, 10,15, 20,25, 30, 50];
% 如果只想快速测试，可以用: dimensions = [5, 10];

% 预分配结果存储 (所有时间单位均为毫秒)
power_results = cell(length(dimensions), 1);
time_total = cell(length(dimensions), 1);
time_data_gen = cell(length(dimensions), 1);
time_param_est = cell(length(dimensions), 1);
time_stat = cell(length(dimensions), 1);
time_other = cell(length(dimensions), 1);

%% ============================================================
%  主循环：遍历维度
%% ============================================================

for d_idx = 1:length(dimensions)
    current_d = dimensions(d_idx);
    
    fprintf('\n========================================\n');
    fprintf('Running dimension d = %d\n', current_d);
    fprintf('========================================\n');
    
    % 为当前维度分配存储
    power_d = zeros(length(k_values), 1);
    time_total_d = zeros(length(k_values), 1);
    time_data_gen_d = zeros(length(k_values), 1);
    time_param_est_d = zeros(length(k_values), 1);
    time_stat_d = zeros(length(k_values), 1);
    time_other_d = zeros(length(k_values), 1);
    
    % 并行化 k 循环
    parfor pind = 1:length(k_values)
        current_k = k_values(pind);
        
        % 各阶段累加器 (单位: 毫秒)
        t_data_gen_total = 0;
        t_param_est_total = 0;
        t_stat_total = 0;
        reject_count = 0;  % 累计拒绝次数
        
        t_start_k = tic;
        
        % --- 在 B 次重复中累加 ---
        for qind = 1:B
            % ---- 阶段 1: 数据生成 ----
            t1 = tic;
            x = unifrnd(0, 1, N, current_d);
            x1 = x(1:n, :);
            x2 = x((n+1):end, :);
            t_data_gen_total = t_data_gen_total + toc(t1) * 1000;  % 转换为 ms
            
            % ---- 阶段 2: 参数估计与 Bootstrap ----
            t2 = tic;
            
            % 估计参数
            Ba = mean(x1);
            Bb = cov(x1, 1);
            
            % Bootstrap 重采样
            a_par = zeros(A, current_d);
            b_par = zeros(current_d, current_d, A);
            
            for i = 1:A
                Boot = mvnrnd(Ba, Bb, n);
                a_par(i, :) = mean(Boot);
                b_par(:, :, i) = cov(Boot, 1);
            end
            
            muhat = mean(a_par, 1)';
            sighat = mean(b_par, 3);
            
            t_param_est_total = t_param_est_total + toc(t2) * 1000;  % 转换为 ms
            
            % ---- 阶段 3: 模拟样本并计算统计量 ----
            t3 = tic;
            y = mvnrnd(muhat', sighat, m);
            reject = KNNTEST(x2, y, alpha, current_k);
            if reject
                reject_count = reject_count + 1;
            end
            t_stat_total = t_stat_total + toc(t3) * 1000;  % 转换为 ms
        end
        
        % 记录结果 (总时间也转换为 ms)
        total_time = toc(t_start_k) * 1000;
        time_total_d(pind) = total_time;
        time_data_gen_d(pind) = t_data_gen_total;
        time_param_est_d(pind) = t_param_est_total;
        time_stat_d(pind) = t_stat_total;
        time_other_d(pind) = total_time - t_data_gen_total - t_param_est_total - t_stat_total;
        
        % Power = 拒绝率
        power_d(pind) = reject_count / B;
    end
    
    % 存储当前维度的结果
    power_results{d_idx} = power_d;
    time_total{d_idx} = time_total_d;
    time_data_gen{d_idx} = time_data_gen_d;
    time_param_est{d_idx} = time_param_est_d;
    time_stat{d_idx} = time_stat_d;
    time_other{d_idx} = time_other_d;
end

%% ============================================================
%  输出：逐维度详细表格 (时间单位: ms)
%% ============================================================

fprintf('\n\n');
fprintf('================================================================================\n');
fprintf('               KNN TEST: POWER AND TIMING BY DIMENSION (ms)\n');
fprintf('================================================================================\n');

for d_idx = 1:length(dimensions)
    current_d = dimensions(d_idx);
    fprintf('\n---------- Dimension d = %d ----------\n', current_d);
    fprintf('  k    Power    Total (ms)   Data Gen (ms)   Param Est (ms)   Stat (ms)\n');
    fprintf('--------------------------------------------------------------------\n');
    
    for pind = 1:length(k_values)
        fprintf('  %2d   %6.3f    %8.2f      %8.2f       %8.2f       %8.2f\n', ...
            k_values(pind), ...
            power_results{d_idx}(pind), ...
            time_total{d_idx}(pind), ...
            time_data_gen{d_idx}(pind), ...
            time_param_est{d_idx}(pind), ...
            time_stat{d_idx}(pind));
    end
end

%% ============================================================
%  输出：聚合对比表格 (Stat Time 增长因子)
%% ============================================================

fprintf('\n\n');
fprintf('================================================================================\n');
fprintf('               KNN STAT TIME GROWTH FACTOR (relative to k=1) BY DIMENSION\n');
fprintf('================================================================================\n');
fprintf('  d    k=1 (ms)   k=3 (ms)   k=5 (ms)   k=10 (ms)   Growth (1→10)\n');
fprintf('--------------------------------------------------------------------\n');

for d_idx = 1:length(dimensions)
    current_d = dimensions(d_idx);
    stat_time = time_stat{d_idx};
    growth = stat_time(end) / stat_time(1);
    fprintf('  %2d    %8.2f   %8.2f   %8.2f   %8.2f      %6.2fx\n', ...
        current_d, ...
        stat_time(1), stat_time(3), stat_time(5), stat_time(end), growth);
end
fprintf('================================================================================\n');

%% ============================================================
%  输出：LaTeX 表格 (Stat Time in ms)
%% ============================================================

fprintf('\n\n');
fprintf('%% ===== LaTeX TABLE: KNN Stat Time by Dimension (ms) =====\n');
fprintf('\\begin{table}[htbp]\n');
fprintf('\\centering\n');
fprintf('\\caption{KNN statistic computation time (ms) for different $k$ and dimension $d$ ($N=%d$).}\n', N);
fprintf('\\label{tab:k_time_by_dim_ms}\n');
fprintf('\\begin{tabular}{c ');

for d_idx = 1:length(dimensions)
    fprintf('c ');
end
fprintf('}\n');

fprintf('\\hline\n');
fprintf('$k$ ');
for d_idx = 1:length(dimensions)
    fprintf('& $d=%d$ ', dimensions(d_idx));
end
fprintf('\\\\\n');
fprintf('\\hline\n');

for pind = 1:length(k_values)
    fprintf('  %2d ', k_values(pind));
    for d_idx = 1:length(dimensions)
        fprintf('& %8.2f ', time_stat{d_idx}(pind));
    end
    fprintf('\\\\\n');
end
fprintf('\\hline\n');
fprintf('\\end{tabular}\n');
fprintf('\\end{table}\n');
fprintf('%% ==============================================\n');

%% ============================================================
%  输出：LaTeX 表格 (增长因子)
%% ============================================================

fprintf('\n\n');
fprintf('%% ===== LaTeX TABLE: Growth Factor by Dimension =====\n');
fprintf('\\begin{table}[htbp]\n');
fprintf('\\centering\n');
fprintf('\\caption{Growth factor of KNN statistic time relative to $k=1$ for different dimensions.}\n');
fprintf('\\label{tab:k_growth_by_dim}\n');
fprintf('\\begin{tabular}{c ');

for d_idx = 1:length(dimensions)
    fprintf('c ');
end
fprintf('}\n');

fprintf('\\hline\n');
fprintf('$k$ ');
for d_idx = 1:length(dimensions)
    fprintf('& $d=%d$ ', dimensions(d_idx));
end
fprintf('\\\\\n');
fprintf('\\hline\n');

for pind = 1:length(k_values)
    fprintf('  %2d ', k_values(pind));
    for d_idx = 1:length(dimensions)
        growth = time_stat{d_idx}(pind) / time_stat{d_idx}(1);
        fprintf('& %6.2fx ', growth);
    end
    fprintf('\\\\\n');
end
fprintf('\\hline\n');
fprintf('\\end{tabular}\n');
fprintf('\\end{table}\n');
fprintf('%% ==============================================\n');

%% ============================================================
%  输出：Markdown 表格 (审稿人回复用)
%% ============================================================

fprintf('\n\n');
fprintf('=== Markdown Table: KNN Stat Time by Dimension (ms) ===\n');
fprintf('| k ');
for d_idx = 1:length(dimensions)
    fprintf('| d=%d ', dimensions(d_idx));
end
fprintf('|\n');

fprintf('|---');
for d_idx = 1:length(dimensions)
    fprintf('|---');
end
fprintf('|\n');

for pind = 1:length(k_values)
    fprintf('| %2d ', k_values(pind));
    for d_idx = 1:length(dimensions)
        fprintf('| %8.2f ', time_stat{d_idx}(pind));
    end
    fprintf('|\n');
end

%% ============================================================
%  可视化：不同维度下的 Stat Time vs k (ms)
%% ============================================================

figure('Position', [100, 100, 1200, 600]);

% 子图 1: Stat Time vs k (不同维度)
subplot(1, 2, 1);
colors = lines(length(dimensions));
hold on;
for d_idx = 1:length(dimensions)
    plot(k_values, time_stat{d_idx}, 'o-', ...
        'Color', colors(d_idx,:), ...
        'LineWidth', 2, ...
        'MarkerSize', 6, ...
        'MarkerFaceColor', colors(d_idx,:));
end
xlabel('Number of neighbors $k$', 'Interpreter', 'latex');
ylabel('Statistic computation time (ms)', 'Interpreter', 'latex');
title('KNN Stat Time vs $k$ by Dimension', 'Interpreter', 'latex');
legend(arrayfun(@(d) sprintf('d=%d', d), dimensions, 'UniformOutput', false), ...
    'Location', 'northwest');
grid on;
hold off;

% 子图 2: Growth Factor vs k (不同维度)
subplot(1, 2, 2);
hold on;
for d_idx = 1:length(dimensions)
    growth = time_stat{d_idx} / time_stat{d_idx}(1);
    plot(k_values, growth, 'o-', ...
        'Color', colors(d_idx,:), ...
        'LineWidth', 2, ...
        'MarkerSize', 6, ...
        'MarkerFaceColor', colors(d_idx,:));
end
% 理想线性增长参考线
plot(k_values, k_values, 'k--', 'LineWidth', 2, 'DisplayName', 'Ideal linear');
xlabel('Number of neighbors $k$', 'Interpreter', 'latex');
ylabel('Growth Factor (relative to k=1)', 'Interpreter', 'latex');
title('Growth Factor vs $k$ by Dimension', 'Interpreter', 'latex');
legend([arrayfun(@(d) sprintf('d=%d', d), dimensions, 'UniformOutput', false), {'Ideal linear'}], ...
    'Location', 'northwest');
grid on;
hold off;

sgtitle(sprintf('KNN Computational Cost Across Dimensions (N=%d, B=%d, A=%d)', N, B, A));

%% ============================================================
%  导出 CSV 文件 (时间单位: ms)
%% ============================================================

% 创建汇总表格
k_col = k_values';
stat_table = zeros(length(k_values), length(dimensions));
for d_idx = 1:length(dimensions)
    stat_table(:, d_idx) = time_stat{d_idx};
end

% 同时导出总时间
total_table = zeros(length(k_values), length(dimensions));
for d_idx = 1:length(dimensions)
    total_table(:, d_idx) = time_total{d_idx};
end

T_stat = array2table([k_col, stat_table], ...
    'VariableNames', [{'k'}, arrayfun(@(d) sprintf('d_%d_stat_ms', d), dimensions, 'UniformOutput', false)]);
T_total = array2table([k_col, total_table], ...
    'VariableNames', [{'k'}, arrayfun(@(d) sprintf('d_%d_total_ms', d), dimensions, 'UniformOutput', false)]);

writetable(T_stat, 'knn_stat_time_by_dimension_ms.csv');
writetable(T_total, 'knn_total_time_by_dimension_ms.csv');
fprintf('\nResults exported to: knn_stat_time_by_dimension_ms.csv\n');
fprintf('Results exported to: knn_total_time_by_dimension_ms.csv\n');


save Compute_Cost_of_K_7_7.mat
