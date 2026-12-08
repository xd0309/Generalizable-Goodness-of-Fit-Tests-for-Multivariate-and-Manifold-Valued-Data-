clear; clc; rng(0);
alpha = 0.05;
k = 3;
perm_repeat = 15; % 每组重复次数，平均消噪

% 测试配置
dim_list = [5,10,20,30];
N_list = [200, 500, 1000];

fprintf('Dim | Sample N | AvgOurs(s) | AvgHenze(s) | SpeedRatio(E/K)\n');
fprintf('-----------------------------------------------------------\n');
res = [];

for d = dim_list
    for N = N_list
        t_knn_all = zeros(perm_repeat,1);
        t_eng_all = zeros(perm_repeat,1);
        for r = 1:perm_repeat
            % 生成观测样本x
            x = randn(N, d);
            % 由x估参生成模拟样本y（和你原始代码逻辑一致）
            mu = mean(x,1);
            sig = cov(x,1);
            y = mvnrnd(mu, sig, N);
            
            % KNN计时
            tic;
            KNNTEST(x, y, alpha, k);
            tk = toc;
            t_knn_all(r) = tk;
            
            % Energy计时
            tic;
            KNNtest_Henze(x, y, alpha, k);
            th = toc;
            t_eng_all(r) = th;
        end
        avgK = mean(t_knn_all);
        avgH = mean(t_eng_all);
        ratio = avgH / avgK;
        res = [res; d, N, avgK, avgH, ratio];
        fprintf('%2d  | %4d     | %.4f      | %.4f        | %.2f\n',d,N,avgK,avgH,ratio);
    end
end

% 输出表格
disp(array2table(res,'VariableNames',...
    {'Dimension','SampleSize','TimeKNN','TimeEnergy','EnergyVsKNN'}));



