%% MV X MVt(5), Y MVN - High Dimension Space

clear
k = 3;
A = 1000; % Bootstrap样本数
B = 1000; % 蒙特卡洛重复次数

N = 200; % 样本量
lambda = 0.7;
alpha = 0.05;
%d = [100 200 300 400 500];
%d = [500 600 700 800 900 1000];
%d = [100 120 140 160 180 200];
d = 5:5:50;
% 初始化结果矩阵
powerE = zeros(length(d), 1);
powerK = zeros(length(d), 1);

% 启动并行池
if isempty(gcp('nocreate'))
    parpool; % 使用默认配置启动并行池
end

tic
% 外层循环 - 遍历不同维度
parfor cind = 1:length(d)
    current_d = d(cind);
    current_n = round(N*lambda);

    % 生成t分布数据 (自由度为5)
    x = trnd(5, N, current_d); % t分布生成数据
    x1 = x(1:current_n, :);
    x2 = x((current_n+1):end, :);

    % 估计参数 (用于生成Boot)
    mu = mean(x1);
    sig = cov(x1,1);

    % Bootstrap估计muhat和sighat (从正态分布生成)
    a_temp = zeros(A, current_d);
    b_temp = zeros(current_d, current_d, A);

    for i = 1:A
        Boot = mvnrnd(mu, sig, current_n); % 从正态分布生成Boot
        a_temp(i, :) = mean(Boot);
        b_temp(:, :, i) = cov(Boot,1);
    end

    muhat = mean(a_temp, 1);
    sighat = zeros(current_d);
    for i = 1:A
        sighat = sighat + b_temp(:,:,i);
    end
    sighat = sighat/A;  % 改用算术平均替代几何平均

    % 蒙特卡洛模拟
    local_rejectE = zeros(1, B);
    local_rejectK = zeros(1, B);
    local_sK = zeros(1, B);

    for pind = 1:B
        y = mvnrnd(muhat, sighat, current_n); % 从正态分布生成y
        [local_rejectK(pind), local_sK(pind)] = KNNTEST(x2, Boot, alpha, k);
        local_rejectE(pind) = etest_new(x2, Boot, A, alpha);
    end

    % 直接赋值标量结果
    powerE(cind) = mean(local_rejectE);
    powerK(cind) = mean(local_rejectK);
end
toc

powerE
powerK


save KvsE_High_8_18.mat


%%
%Multivariate scenario under HA, X from MVUniform, Y from MVN
%Variate sample size and dimensionality
clear
k = 3;
A = 1000;
B = 1000;
lambda = 0.7;
N = 200;
alpha = 0.05;
d = 5:5:50;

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

save KvsE_High_7_28.mat

d =5:5:30;
figure
% 在 figure 后添加
set(gcf, 'Units', 'inches');
set(gcf, 'Position', [0 0 8 6]); % 设置图形大小（宽6英寸，高4英寸）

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