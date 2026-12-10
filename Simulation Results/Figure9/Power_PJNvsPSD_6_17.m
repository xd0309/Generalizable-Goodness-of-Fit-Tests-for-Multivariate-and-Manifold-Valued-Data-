    %Power test for PJN vs PSD
%Section 4.3, Table 4
%Only use Case 3
clear
tic

%N = [100 150 200 250 300]; %Size_Wish_6_12_2.mat
N = 200:50:500;
lambda = 0.7;
B = 1000;
A = 1000;
k = 3;
alpha = 0.05;

sK=zeros(1,B);
rejectK = zeros(1,B);
% mind = 3;
% i = 2;
% l = 1;
% pind = 4;

% 启动并行池
if isempty(gcp('nocreate'))
    parpool;
end

%Case 1 Power_PJNvsPSD_6_17_1.mat
% mu = [2 2 2];
% sig = eye(3);

%Case 2 Power_PJNvsPSD_6_17_2.mat
% mu = [1 1 1];
% sig = [6 0 0;0 8 0;0 0 3];

%Case 3 Power_PJNvsPSD_6_17_3.mat
mu = [0 0 5];
sig = [1 0 0;0 15 0;0 0 1];

parfor mind = 1:length(N)
    current_N = N(mind);
    current_n = round(current_N * lambda);
    m = current_N - current_n;
    x = projnormrnd(mu,sig,current_N);
    x1 = x(1:current_n,:);
    x2 = x(current_n+1:current_N,:);
    n1 = size(x1,1);
    n2 = size(x2,1);
    [muhat, khat] = powerspheremle(x1);
    ahat = cell(A,1);
    bhat = zeros(A,1);
    for i = 1:A
        Boot = powerspherernd2(muhat,khat,current_n);
        [ahat{i}, bhat(i)] = powerspheremle(Boot);
    end
    % Estimation
    amat= cell2mat(ahat);
    muA = mean(amat);
    kA = mean(bhat);

        % 测试
    rejectK = zeros(1, B);
    rejectE = zeros(1, B);


    for pind = 1:B

        y = powerspherernd2(muA,kA,current_n);
        [rejectK(pind)] = KNNTEST(x2,y,alpha,k);
        [rejectE(pind)] = etest_mv(x2,y,A,alpha);

    end

    powerK(mind)=mean(rejectK);
    powerE(mind)=mean(rejectE);

end
toc

powerK
powerE


figure
set(gcf, 'Units', 'inches');
set(gcf, 'Position', [0 0 8 6]); % 设置图形大小（宽6英寸，高4英寸）
plot(N,powerK,"b", 'LineWidth', 2)
hold on
plot(N,powerE,"g", 'LineWidth', 2)
xlabel('sample size','FontSize', 16)
ylabel('power','FontSize', 16)
hold off
legend("KNN","Energy",'FontSize', 16)
title("Power Comparison",'FontSize', 16)

save Power_PJNvsPSD_6_17_3.mat


%% For Figure 9
clear
tic

%N = [100 150 200 250 300]; %Size_Wish_6_12_2.mat
N = 200:50:500;
lambda = 0.7;
B = 1000;
A = 1000;
k = 3;
alpha = 0.05;

sK=zeros(1,B);
rejectK = zeros(1,B);
% mind = 3;
% i = 2;
% l = 1;
% pind = 4;

% 启动并行池
if isempty(gcp('nocreate'))
    parpool;
end

%Case 1 Power_PJNvsPSD_6_17_1.mat
% mu = [2 2 2];
% sig = eye(3);

%Case 2 Power_PJNvsPSD_6_17_2.mat
% mu = [1 1 1];
% sig = [6 0 0;0 8 0;0 0 3];

%Case 3 Power_PJNvsPSD_6_17_3.mat
mu = [0 0 5];
sig = [1 0 0;0 15 0;0 0 1];

for mind = 1:length(N)
    current_N = N(mind);
    current_n = round(current_N * lambda);
    m = current_N - current_n;
    x = projnormrnd(mu,sig,current_N);
    x1 = x(1:current_n,:);
    x2 = x(current_n+1:current_N,:);
    n1 = size(x1,1);
    n2 = size(x2,1);
    [muhat, khat] = powerspheremle(x1);
    ahat = cell(A,1);
    bhat = zeros(A,1);
    parfor i = 1:A
        Boot = powerspherernd2(muhat,khat,current_n);
        [ahat{i}, bhat(i)] = powerspheremle(Boot);
    end
    % Estimation
    amat= cell2mat(ahat);
    muA = mean(amat);
    kA = mean(bhat);

        % 测试
    rejectK = zeros(1, B);
    rejectE = zeros(1, B);


    for pind = 1:B

        y = powerspherernd2(muA,kA,current_n);
        [rejectK(pind)] = KNNTEST(x2,y,alpha,k);
        [rejectE(pind)] = etest_mv(x2,y,A,alpha);

    end

    powerK(mind)=mean(rejectK);
    powerE(mind)=mean(rejectE);

end
toc

[xs ys zs]=sphere(50);

figure(20)
surf(xs,ys,zs,'EdgeColor','none')'

axis equal
colormap gray
hold on
plot3(y(:,1),y(:,2),y(:,3),'sb','MarkerFaceColor','blue')
plot3(x(:,1),x(:,2),x(:,3),'or','MarkerFaceColor','red')
hold off