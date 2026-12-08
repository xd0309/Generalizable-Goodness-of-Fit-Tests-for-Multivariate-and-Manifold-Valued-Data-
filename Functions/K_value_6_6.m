clear
tic

% 设置并行池（如果尚未启动）
if isempty(gcp('nocreate'))
    parpool; % 启动默认并行池
end

% 参数设置
alpha = 0.05;
N = 200;
lambda = 0.3;
n = round(lambda * N);
m = N - n;
B = 1000;
A = 1000;
k = 1:1:10;
P = [2,4,6,8,10,20]; % K_12_16_high.mat

% 预分配结果矩阵
power = zeros(length(k), length(P));

% 主循环 - 并行化最外层循环
parfor pind = 1:length(k)
    current_k = k(pind);
    temp_power = zeros(1, length(P));
    
    for mind = 1:length(P)
        current_P = P(mind);
        Reject = zeros(1, B);
        
        % 预分配内存
        x1_all = zeros(n, current_P, B);
        x2_all = zeros(m, current_P, B);
        
        % 批量生成数据（减少循环开销）
        for qind = 1:B
            x = unifrnd(0, 1, N, current_P);
            x1_all(:, :, qind) = x(1:n, :);
            x2_all(:, :, qind) = x((n+1):end, :);
        end
        
        % 主计算部分
        for qind = 1:B
            x1 = x1_all(:, :, qind);
            x2 = x2_all(:, :, qind);
            
            % 估计参数
            Ba = mean(x1);
            Bb = cov1para(x1);
            
            % 并行bootstrap
            a_par = zeros(A, current_P);
            b_par = zeros(current_P, current_P, A);
            
            for i = 1:A
                Boot = mvnrnd(Ba, Bb, n);
                a_par(i, :) = mean(Boot);
                b_par(:, :, i) = cov1para(Boot);
            end
            
            % 计算最终估计
            muhat = mean(a_par, 1)';
            log_b = zeros(size(b_par));
            for i = 1:A
                log_b(:,:,i) = logm(b_par(:,:,i));  % 矩阵对数
            end
            sighat = expm(mean(log_b, 3));
            % 模拟样本并检验
            y = mvnrnd(muhat', sighat, m);
            Reject(qind) = KNNTEST(x2, y, alpha, current_k);
        end
        
        temp_power(mind) = mean(Reject);
    end
    
    power(pind, :) = temp_power;
end
toc

% 保存结果
save K_value_7_11.mat 
% 可视化
figure
hold on
colors = lines(length(P));
for i = 1:length(P)
    plot(k, power(:, i), 'Color', colors(i, :), 'LineWidth', 1.5)
end
xlabel("k")
ylabel('power')
legend("d=2", "d=4", "d=6", "d=8", "d=10","d=20")
grid on
hold off

%save K_value_4_27_1.mat

