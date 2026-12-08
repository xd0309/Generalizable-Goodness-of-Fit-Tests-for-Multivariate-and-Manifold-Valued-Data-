%Multivariate: X from MVN, Y from MVN, under HA
%Variate dimension, fixed sample size
clear
tic


alpha = 0.05;
N = 200;
lambda = 0.1:0.1:0.9;
B = 100;
A = 100;
k = 3;
P = 20;

% 预分配结果数组
power_result = zeros(length(lambda), length(P)); % 重命名避免与函数冲突

% 将最耗时的循环设为parfor
parfor pind = 1:length(lambda)
    current_lambda = lambda(pind);
    current_n = round(N*current_lambda);  % 确保是整数
    temp_power = zeros(1, length(P));  % 临时存储每个pind的结果

    for mind = 1:length(P)
        current_P = P(mind);
        current_Reject = zeros(1, B);  % 每个mind有自己的Reject数组

        for qind = 1:B
            % 生成数据
            x = unifrnd(0, 1, N, current_P);


            x1 = x(1:current_n, :);
            x2 = x((current_n+1):end, :);

            % 计算统计量
            Ba = mean(x1);
            Bb = cov(x1, 1);


            a = zeros(A, current_P);
            b = zeros(current_P, current_P, A);


            % 使用数组操作替代cell数组
            for i = 1:A
                Boot = mvnrnd(Ba, Bb, current_n);
                a(i, :) = mean(Boot);
                b(:, :, i) = cov(Boot, 1);
            end

            % 计算估计值
            muhat = mean(a, 1)';
            bhat = mean(b, 3);

            % 模拟样本
            m_val = N - current_n;
            y = mvnrnd(muhat', bhat, m_val);

            % 运行测试
            current_Reject(qind) = KNNTEST(x2, y, alpha, k);
        end

        % 存储临时结果
        temp_power(mind) = gather(mean(current_Reject));
    end

    % 将临时结果赋给输出变量
    power_result(pind, :) = temp_power;
end

toc
disp('Power results:');
disp(power_result);

P20 = power_result;
save('Ratio_5_26.mat', 'P20', '-append');

load Ratio_5_26.mat
figure%save as Ratio_4_20_5.eps
plot(lambda,P2)
hold on
plot(lambda,P4)
plot(lambda,P6)
plot(lambda,P8)
plot(lambda,P10)
plot(lambda,P20)
pl.Color = 'red';
hold off
xlabel('lambda')
ylabel('power')
legend("d=2","d=4","d=6","d=8","d=10","d=20")
title('Under HA')


% figure
% plot(lambda,P8)

%% Multivariate: X from MVN, Y from MVN, under H0
%Variate dimension, fixed sample size
clear
tic


alpha = 0.05;
N = 200;
lambda = 0.1:0.1:0.9;
B = 100;
A = 100;
k = 3;
P = 20;

% 预分配结果数组
power_result = zeros(length(lambda), length(P)); % 重命名避免与函数冲突

% 将最耗时的循环设为parfor
parfor pind = 1:length(lambda)
    current_lambda = lambda(pind);
    current_n = round(N*current_lambda);  % 确保是整数
    temp_power = zeros(1, length(P));  % 临时存储每个pind的结果

    for mind = 1:length(P)
        current_P = P(mind);
        current_Reject = zeros(1, B);  % 每个mind有自己的Reject数组

        for qind = 1:B
            % 生成数据
            x = unifrnd(0, 1, N, current_P);

            % 分割数据
            x1 = x(1:current_n, :);  % 训练集
            x2 = x((current_n+1):end, :);  % 测试集

            % 计算统计量（每个维度的最小值和最大值）
            Ba = min(min(x1, [], 1));  % 1×current_P
            Bb = max(max(x1, [], 1));  % 1×current_P

            % 预分配存储空间
            a = zeros(A, current_P);  % 存储每次迭代的 min(Boot)
            b = zeros(A, current_P);  % 存储每次迭代的 max(Boot)

            % Bootstrap 采样
            for i = 1:A
                Boot = unifrnd(Ba, Bb, current_n, current_P);  % 从 Ba~Bb 生成样本
                a(i, :) = min(Boot, [], 1);  % 记录 min
                b(i, :) = max(Boot, [], 1);  % 记录 max
            end

            % 计算估计值（确保结果为行向量）
            ahat = min(mean(a, 1));  % 1×current_P
            bhat = max(mean(b, 1));  % 1×current_P

            % 生成新样本（确保维度匹配）
            y = unifrnd(ahat, bhat, current_n, current_P);  % 正确维度输入

            % 运行测试
            current_Reject(qind) = KNNTEST(x2, y, alpha, k);
        end

        % 存储临时结果
        temp_power(mind) = gather(mean(current_Reject));
    end

    % 将临时结果赋给输出变量
    power_result(pind, :) = temp_power;
end

toc
disp('Power results:');
disp(power_result);

%save('Ratio_5_27.mat')
P20 = power_result;
save('Ratio_5_27.mat', 'P20', '-append');

load Ratio_5_27.mat
figure%save as Ratio_4_20_5.eps
plot(lambda,P2)
hold on
plot(lambda,P4)
plot(lambda,P6)
plot(lambda,P8)
plot(lambda,P10)
plot(lambda,P20)
pl.Color = 'red';
hold off
xlabel('lambda')
ylabel('power')
legend("d=2","d=4","d=6","d=8","d=10","d=20")
title('Under H0')


%% Multivariate: X from MVN, Y from MVN, under HA
%Variate dimension, fixed sample size
clear
tic


alpha = 0.05;
N = 200;
lambda = 0.1:0.1:0.9;
B = 1000;
A = 1000;
k = 3;
P = 4;

% 预分配结果数组
power_result = zeros(length(lambda), length(P)); % 重命名避免与函数冲突

% 将最耗时的循环设为parfor
parfor pind = 1:length(lambda)
    current_lambda = lambda(pind);
    current_n = round(N*current_lambda);  % 确保是整数
    temp_power = zeros(1, length(P));  % 临时存储每个pind的结果

    for mind = 1:length(P)
        current_P = P(mind);
        current_Reject = zeros(1, B);  % 每个mind有自己的Reject数组

        for qind = 1:B
            % 生成数据
            mu = zeros(current_P,1);
            sig = eye(current_P);
            x = mvnrnd(mu,sig,N);


            x1 = x(1:current_n, :);
            x2 = x((current_n+1):end, :);

            % 计算统计量
            Ba = mean(x1);
            Bb = cov1para(x1);


            a = zeros(A, current_P);
            b = zeros(current_P, current_P, A);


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

            % 运行测试
            current_Reject(qind) = KNNTEST(x2, y, alpha, k);
        end

        % 存储临时结果
        temp_power(mind) = gather(mean(current_Reject));
    end

    % 将临时结果赋给输出变量
    power_result(pind, :) = temp_power;
end

toc
disp('Power results:');
disp(power_result);

P4 = power_result;
save('Ratio_5_28.mat')
save('Ratio_5_28.mat', 'P4', '-append');

load Ratio_5_28.mat
figure%save as Ratio_4_20_5.eps
plot(lambda,P2)
hold on
plot(lambda,P4)
plot(lambda,P6)
plot(lambda,P8)
plot(lambda,P10)
plot(lambda,P20)
pl.Color = 'red';
hold off
xlabel('lambda')
ylabel('power')
legend("d=2","d=4","d=6","d=8","d=10","d=20")
title('Under H0')