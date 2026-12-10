clear
tic

alpha = 0.05;
N = 1000;
lambda = 0.7;  % 直接使用lambda替代r
m = round((1-lambda)*N);
n = N - m;
B = 1000;
A = 1000;
k_values = 1:1:10;
P_values = 5:5:30;
num_k = length(k_values);
num_P = length(P_values);
power = zeros(num_k, num_P);

% 预先启动并行池
if isempty(gcp('nocreate'))
    parpool;
end

for pind = 1:num_k
    k = k_values(pind);
    fprintf('开始运行 k = %d...\n', k);
    k_tic = tic;  % 开始计时当前k值的循环
    for mind = 1:num_P
        P = P_values(mind);
        Reject = zeros(1, B);
        
        parfor qind = 1:B
            % 生成数据
            x = rand(N, P);  % 比unifrnd更快
            x1 = x(1:n, :);
            x2 = x((n+1):end, :);
            
            % 估计参数
            Ba = mean(x1);
            Bb = cov(x1, 1);
            
            % 预分配内存
            a_temp = zeros(A, P);
            b_temp = zeros(P, P, A);
            
            for i = 1:A
                Boot = mvnrnd(Ba, Bb, n);
                a_temp(i, :) = mean(Boot);
                b_temp(:, :, i) = cov(Boot, 1);
            end
            
            % 计算估计值
            muhat = mean(a_temp, 1)';
            sighat = mean(b_temp, 3);
            
            % 生成测试样本并运行测试
            y = mvnrnd(muhat', sighat, m);
            Reject(qind) = KNNTEST(x2, y, alpha, k);
        end
        
        power(pind, mind) = mean(Reject);
        %fprintf('k=%d, P=%d completed - Power: %.4f\n', k, P, power(pind, mind));
    end
    k_toc = toc(k_tic);  % 结束计时
    fprintf('k = %d 完成，耗时 %.2f 秒\n', k, k_toc);
end


total_toc = toc;
fprintf('总运行时间: %.2f 秒\n', total_toc);
power


figure
set(gcf, 'Units', 'inches');
set(gcf, 'Position', [0 0 8 6]); % 设置图形大小（宽6英寸，高4英寸）

% 保存时调整
exportgraphics(gcf, ' K_value_7_28_1.pdf', 'ContentType', 'vector',...
               'BackgroundColor','none', 'Padding', 'tight');
hold on
plot(k_values,power(:,1), 'LineWidth', 2)
plot(k_values,power(:,2), 'LineWidth', 2)
plot(k_values,power(:,3), 'LineWidth', 2)
plot(k_values,power(:,4), 'LineWidth', 2)
plot(k_values,power(:,5), 'LineWidth', 2)
plot(k_values,power(:,6), 'LineWidth', 2)
%plot(k,power(:,7))
xlabel("k", 'FontSize', 16)
ylabel('power', 'FontSize', 16)
legend("d=5","d=10","d=15","d=20","d=25","d=30", 'FontSize', 12)
%legend("d=50","d=100","d=150","d=200","d=250","d=300")
hold off
% 可选：设置坐标轴刻度字体大小
set(gca, 'FontSize', 14)  % 坐标轴刻度字体大小14

% 可选：添加网格线
grid on
grid on



save K_value_7_28_2.mat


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
ylim([0,0.2])
t1 = [0 30];
t2 = [alpha alpha];
pl = line(t1,t2);
pl.Color = 'red';
hold off

% 设置坐标轴标签和标题（字体大小16）
xlabel('Dimension', 'FontSize', 16)
ylabel('Power', 'FontSize', 16)
title("Null", 'FontSize', 16)

% 设置图例（字体大小16）
legend("Energy", 'KNN', 'Significance level', 'FontSize', 16)

% 可选：设置坐标轴刻度字体大小
set(gca, 'FontSize', 14)  % 坐标轴刻度字体大小14

% 可选：添加网格线
grid on
grid on