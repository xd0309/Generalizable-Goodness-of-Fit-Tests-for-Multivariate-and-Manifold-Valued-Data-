%Multivariate scenario under HA, X from MVUniform, Y from MVN
%Variate sample size and dimensionality
clear
k = 3;
A = 1000;
B = 1000;
lambda = 0.3;
N = 200;
alpha = 0.05;
d = [2 4 6 8 10 20];

powerE = zeros(length(d), length(N));
powerK = zeros(length(d), length(N));

tic

% 启动并行池
if isempty(gcp('nocreate'))
    parpool;
end

parfor pind = 1:length(d)
    current_d = d(pind);
    temp_rejectE = zeros(1, length(N));
    temp_rejectK = zeros(1, length(N));

    for qind = 1:length(N)
        current_n = round(N(qind)*lambda);
        rejectE_local = zeros(1, B);
        rejectK_local = zeros(1, B);
        sK_local = zeros(1, B);

        for cind = 1:B
            % 生成数据
            x = unifrnd(-1, 1, N(qind), current_d);
            x1 = x(1:current_n, :);
            x2 = x((current_n+1):end, :);

            % 计算统计量
            Ba = mean(x1);
            Bb = cov1para(x);
            %Emu = mean(x1);
            %Esig = cov1para(x);

            a = zeros(A, current_d);
            b = zeros(current_d, current_d, A);

            % 使用数组操作替代cell数组
            for i = 1:A
                Boot = mvnrnd(Ba, Bb, current_n);
                a(i, :) = mean(Boot);
                b(:, :, i) = cov1para(Boot);
            end

            % 计算估计值
            muhat = mean(a, 1)';
            log_b = zeros(size(b));
            for i = 1:A
                log_b(:,:,i) = logm(b(:,:,i));  % 矩阵对数
            end
            sighat = expm(mean(log_b, 3));

            % 模拟样本
            y = mvnrnd(muhat', sighat, current_n);
            %y_E = mvnrnd(Emu, Esig, current_n);
            [rejectK_local(cind), sK_local(cind)] = KNNTEST(x2,y,alpha,k);
            rejectE_local(cind) = etest_new(x2,y,A,alpha);
        end

        temp_rejectE(qind) = mean(rejectE_local);
        temp_rejectK(qind) = mean(rejectK_local);
    end

    powerE(pind, :) = temp_rejectE;
    powerK(pind, :) = temp_rejectK;
end

toc
powerK
powerE

figure
% 在 figure 后添加
set(gcf, 'Units', 'inches');
set(gcf, 'Position', [0 0 6 4]); % 设置图形大小（宽6英寸，高4英寸）

% 保存时调整
exportgraphics(gcf, 'KvsE_7_14_2.pdf', 'ContentType', 'vector',...
               'BackgroundColor','none', 'Padding', 'tight');
hold on
plot(d, powerE, "green", 'LineWidth', 2)  % 添加线宽设置使曲线更清晰
plot(d, powerK, "blue", 'LineWidth', 2)
hold off

% 设置坐标轴标签和标题（字体大小16）
xlabel('Dimension', 'FontSize', 16)
ylabel('Power', 'FontSize', 16)
title("Alternative Case", 'FontSize', 16)

% 设置图例（字体大小16）
legend("Energy", 'KNN', 'Significance level', 'FontSize', 16)

% 可选：设置坐标轴刻度字体大小
set(gca, 'FontSize', 14)  % 坐标轴刻度字体大小14

% 可选：添加网格线
grid on

save KvsE_7_14_2.mat


%% Multivariate scenario under H0, X and Y both from MVN
%Variate sample size and dimensionality

clear
k = 3;
A = 1000;
B = 1000;
lambda = 0.3;
N = 300;
alpha = 0.05;
d = [2 4 6 8 10 20];

powerE = zeros(length(d), length(N));
powerK = zeros(length(d), length(N));

tic

% 启动并行池
if isempty(gcp('nocreate'))
    parpool;
end

parfor pind = 1:length(d)
    current_d = d(pind);
    temp_rejectE = zeros(1, length(N));
    temp_rejectK = zeros(1, length(N));

    for qind = 1:length(N)
        current_n = round(N(qind)*lambda);
        rejectE_local = zeros(1, B);
        rejectK_local = zeros(1, B);
        sK_local = zeros(1, B);

        for cind = 1:B
            % 生成数据
            mu = zeros(current_d,1);
            sig = eye(current_d);
            x = mvnrnd(mu,sig,N(qind));
            x1 = x(1:current_n, :);
            x2 = x((current_n+1):end, :);

            % 计算统计量
            Ba = mean(x1);
            Bb = cov1para(x1);

            a = zeros(A, current_d);
            b = zeros(current_d, current_d, A);

            % 使用数组操作替代cell数组
            for i = 1:A
                Boot = mvnrnd(Ba, Bb, current_n);
                a(i, :) = mean(Boot);
                b(:, :, i) = cov1para(Boot);
            end

            % 计算估计值
            muhat = mean(a, 1)';
            log_b = zeros(size(b));
            for i = 1:A
                log_b(:,:,i) = logm(b(:,:,i));  % 矩阵对数
            end
            sighat = expm(mean(log_b, 3));

            % 模拟样本
            y = mvnrnd(muhat', sighat, current_n);
            [rejectK_local(cind), sK_local(cind)] = KNNTEST(x2,y,alpha,k);
            rejectE_local(cind) = etest_new(x,y,A,alpha);
        end

        temp_rejectE(qind) = mean(rejectE_local);
        temp_rejectK(qind) = mean(rejectK_local);
    end

    powerE(pind, :) = temp_rejectE;
    powerK(pind, :) = temp_rejectK;
end

toc
powerK
powerE

figure
hold on
plot(d,powerE,"green")
plot(d,powerK,"blue")
ylim([0,0.2])
t1 = [0 20];
t2 = [alpha alpha];
pl = line(t1,t2);
pl.Color = 'red';
hold off
xlabel('dimension')
ylabel('power')
title("Null Case")
legend("Engergy",'KNN','significance level')

save KvsE_7_14_1.mat




%% Multivariate: X and Y both from MVUniform, under H0
% Fixed sample size, variate dimension

clear
tic

alpha = 0.05;
N = 1000;
lambda = 0.4;
n = round(lambda * N);
m = N - n;
B = 100;
A = 100;
k = 3;
P = [2 5 10 15 25 30];

% 初始化结果变量
powerK = zeros(1, length(P));
powerE = zeros(1, length(P));% 修复：变量名统一为 power
RejectK_all = cell(B, 1);  % 显式预存结果
RejectE_all = cell(B, 1);  % 显式预存结果

parfor qind = 1:B
    RejectK = zeros(1, length(P));
    RejectE = zeros(1, length(P));
    
        for mind = 1:length(P)
            % 生成数据
            x = unifrnd(0, 1, N, P(mind));
            x1 = x(1:n, :);
            x2 = x((n+1):N, :);
            
            % 参数估计
            a_min = min(x1);
            a_max = max(x1);
            a_range = a_max - a_min;
            
            % Bootstrap
            a_min_boot = zeros(A, P(mind));
            a_range_boot = zeros(A, P(mind));
            for i = 1:A
                boot_idx = floor(unifrnd(1, n+1, n, 1));
                boot_idx(boot_idx > n) = n;
                boot_sample = x1(boot_idx, :);
                a_min_boot(i, :) = min(boot_sample);
                a_range_boot(i, :) = max(boot_sample) - a_min_boot(i, :);
            end
            
            % 生成 y
            mu_min = mean(a_min_boot);
            mu_range = mean(a_range_boot);
            y = zeros(m, P(mind));
            for dim = 1:P(mind)
                y(:, dim) = unifrnd(mu_min(dim), mu_min(dim) + mu_range(dim), m, 1);
            end

            % 确保输入为 double 并调用检验
            RejectK(mind) = KNNTEST(x2, y, alpha, k);
            RejectE(mind) = etest_new(x2, y, A, alpha);
        end
  
    RejectK_all{qind} = RejectK;
    RejectE_all{qind} = RejectE;
end

% 合并结果
for qind = 1:B
    powerK = powerK + RejectK_all{qind};
    powerE = powerE + RejectE_all{qind};
end
powerK = powerK / B;
powerE = powerE / B;

toc
disp('Power results:');
disp(powerK);
disp(powerE);



