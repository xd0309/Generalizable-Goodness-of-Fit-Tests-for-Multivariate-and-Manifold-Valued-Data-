clear 
load SPDproteins.mat;

tic

alpha = 0.05;
A = 1000;
k = 3;
lambda = 0.7;


 
for pind = 1:8
    if pind == 1
        X = AMP;
    elseif pind == 2
        X = ATP;
    elseif pind ==3
        X = FAD;
    elseif pind == 4
        X = FMN;
    elseif pind == 5
        X = GLC ; X(:,:,26) = [];
    elseif pind == 6
        X = HEM;
    elseif pind == 7
        X = NAD;
    else
        X = PO4;
    end


    N(pind) = size(X,3);
    n = round(lambda*N(pind));
    m = N(pind)-n;  



    for ind = 1:N(pind)
        U(:,:,ind) = logm(X(:,:,ind));
        V(ind,:) = vecd3(U(:,:,ind));
        Xv(ind,:) = vecd3(X(:,:,ind));
    end
    Xv1 = Xv(1:n,:);
    Xv2 = Xv((n+1):N(pind),:);
    V1 = V(1:n,:);
    V2 = V((n+1):N(pind),:);
    a = mean(V1);
    b = cov(V1,1);
    ahat = cell(A,1);
    bhat = cell(A,1);
    parfor i = 1:A
        Boot = mvnrnd(a,b,n);
        ahat{i} = mean(Boot);
        bhat{i} = cov(Boot);
    end
    % Estimation
    amat= cell2mat(ahat);
    muhat = mean(amat);
    sum_matrix = zeros(length(b),length(b));
    % Loop through each cell array and add the matrices together
    for l = 1:numel(bhat)
        current_cell = bhat{l};
        sighat = sum_matrix+current_cell;
        sum_matrix = sighat;
    end
    sighat = sighat/A;
    S = zeros(n,6);
    R = zeros(3,3,n);
    Rv = zeros(n,6);

    S(:,:)= mvnrnd(muhat,sighat,n);
    R(:,:,:) = dataexp33(S(:,:));

    for ind = 1:n
        
        Rv(ind,:) = vecd3(R(:,:,ind));
    end

    [rejectK(pind), sK(pind)] = KNNTEST(Xv2,Rv,alpha,k);
    [rejectE(pind), sE(pind),E(pind)] = etest_new(Xv2, Rv, A, alpha);

end

toc
rejectK 
rejectE

save Protein_8_5_1.mat




% Define ligand names
g1 = 'AMP';
g2 = 'ATP';
g3 = 'FAD';
g4 = 'FMN';
g5 = 'GLC';
g6 = 'HEM';
g7 = 'NAD';
g8 = 'PO4';
g = [g1; g2; g3; g4; g5; g6; g7; g8];


figure;
hold on;

% 1. 计算并绘制显著性阈值线（红色实线）
alpha = 0.05; % 假设显著性水平为0.05，可根据需要修改
t = norminv((1-alpha), 0, 1) * ones(1, 8); 
h_threshold = plot(1:8, t, 'r-', 'LineWidth', 2); 

% 2. 绘制数据点（高于/低于阈值）
above_threshold = sK > t;
h_above = plot(find(above_threshold), sK(above_threshold), 'b+', 'MarkerSize', 10, 'LineWidth', 2);

below_threshold = sK <= t;
h_below = plot(find(below_threshold), sK(below_threshold), 'bo', 'MarkerSize', 8, 'LineWidth', 2, 'MarkerFaceColor', 'w');

hold off;

% 3. 设置X轴标签（配体名称）
xticks(1:8);  
xticklabels(g);  

% 4. 坐标轴标签（增大字体）
xlabel('Ligand', 'FontSize', 16);
ylabel('Test Statistics', 'FontSize', 16);

% 5. 图例（包含阈值说明）
legend([h_threshold, h_above(1), h_below(1)], ...
    {sprintf('Significance Level (α=%.2f)', alpha), ...
     'Above Threshold (+)', 'Below Threshold (o)'}, ...
    'Location', 'best', 'FontSize', 12);

% 6. 图形美化
grid on;
set(gca, 'FontSize', 14); % 坐标轴字体大小
title('Statistical Significance of Ligands', 'FontSize', 16);



% Create the plot for Energy test
figure;
hold on;

% 1. 绘制阈值线（E）——红色实线
h_threshold = plot(1:8, E, 'r-', 'LineWidth', 2);  

% 2. 初始化图例句柄
h_above = gobjects(0);  % 存储高于阈值的点
h_below = gobjects(0);  % 存储低于阈值的点

% 3. 绘制数据点（高于/低于阈值）
for i = 1:8
    if sE(i) > E(i)
        % 高于阈值：蓝色 "+"
        h_above = plot(i, sE(i), 'b+', 'MarkerSize', 10, 'LineWidth', 2);
    else
        % 低于阈值：蓝色 "o"（空心圆）
        h_below = plot(i, sE(i), 'bo', 'MarkerSize', 8, 'LineWidth', 2, 'MarkerFaceColor', 'w');
    end
end

hold off;

% 4. 设置X轴标签（配体名称）
xticks(1:8);  
xticklabels(g);  

% 5. 添加坐标轴标签
xlabel('Ligand', 'FontSize', 16);
ylabel('Test Statistics', 'FontSize', 16);

% 6. 添加图例（包括阈值线）
legend([h_threshold, h_above(1), h_below(1)], ...
    {'Significance Level (E)', 'Above Threshold (+)', 'Below Threshold (o)'}, ...
    'Location', 'best');

% 7. 美化图形
grid on;
set(gca, 'FontSize', 14); % 坐标轴字体大小
title('Comparison of Test Statistics with Threshold');