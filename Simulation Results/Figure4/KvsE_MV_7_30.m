% Multivariate scenario under H0, X and Y both from MVN
%Variate sample size and dimensionality

clear
k = 3;
A = 100;
B = 100;
lambda = 0.7;
N = 200;
alpha = 0.05;
d = 5:5:30;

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
            % 修改参数估计部分（更稳健的估计方法）
            sighat = zeros(current_d);
            for i = 1:A
                sighat = sighat + b(:,:,i);
            end
            sighat = sighat/A;  % 改用算术平均替代几何平均

            % 或者加入正则化（当d较大时）
            % sighat = sighat + 0.01*eye(current_d);

            % 检查etest_new的实现
            % 可能需要调整其内部参数或核函数选择
            % 模拟样本
            y = mvnrnd(muhat, sighat, current_n);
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

% figure
% hold on
% plot(d,powerE,"green")
% plot(d,powerK,"blue")
% ylim([0,0.2])
% t1 = [0 30];
% t2 = [alpha alpha];
% pl = line(t1,t2);
% pl.Color = 'red';
% hold off
% xlabel('dimension','FontSize', 16)
% ylabel('power','FontSize', 16)
% title("Null Case",'FontSize', 16)
% legend("Engergy",'KNN','significance level','FontSize', 16)

save KvsE_MV_7_30_1.mat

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