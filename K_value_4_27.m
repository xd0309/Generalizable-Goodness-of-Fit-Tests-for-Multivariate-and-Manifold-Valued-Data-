clear
tic

if isempty(gcp('nocreate'))
    parpool; % 启动默认并行池
end

alpha = 0.05;
N = 300;
lambda = 0.7;
n = round(lambda * N);
m = N - n;
B = 200;
A = 200;
k = 1:2:9;
P = 2;
%P = [2, 4, 6, 8, 10]; % K_12_16.mat
% P = [50, 100, 150, 200, 250, 300]; % K_12_16_high.mat

power = zeros(length(k), length(P)); % 预分配结果矩阵

% 外置 parfor 循环（并行化最外层循环）
parfor pind = 1:length(k)
    current_k = k(pind);
    temp_power = zeros(1, length(P));
    
    for mind = 1:length(P)
        current_P = P(mind);
        Reject = zeros(1, B);
        
        for qind = 1:B
            % 生成均匀分布数据
            x = unifrnd(0, 1, N, current_P);
            x1 = x(1:n, :);
            x2 = x(n+1:end, :);
            
            % Bootstrap 估计均值和协方差
            Ba = mean(x1);
            Bb = cov1para(x1);
            
            % 预分配并并行计算 Bootstrap
            a_temp = zeros(A, current_P);
            b_temp = zeros(current_P, current_P, A);
            
            for i = 1:A
                Boot = mvnrnd(Ba, Bb, n);
                a_temp(i, :) = mean(Boot);
                b_temp(:, :, i) = cov1para(Boot);
            end
            
            % 计算 muhat 和 sighat
            muhat = mean(a_temp, 1)';
            sighat = mean(b_temp, 3);
            
            % 生成 y 并运行检验
            y = mvnrnd(muhat', sighat, m);
            Reject(qind) = KNNTEST(x2, y, alpha, current_k);
        end
        
        temp_power(mind) = mean(Reject);
    end
    
    power(pind, :) = temp_power;
end

toc
disp(power);

figure
hold on
plot(k,power(:,1))
plot(k,power(:,2))
plot(k,power(:,3))
plot(k,power(:,4))
plot(k,power(:,5))
plot(k,power(:,6))
%plot(k,power(:,7))
xlabel("k")
ylabel('power')
legend("d=2","d=4","d=6","d=8","d=10","d=20")

hold off

%save K_value_4_27_1.mat

