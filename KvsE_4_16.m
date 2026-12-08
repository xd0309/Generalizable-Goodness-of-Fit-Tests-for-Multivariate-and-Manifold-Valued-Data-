% Figure 1
clear all
tic

%N = [100 150 200 250 300];
N = 50:20:150;
lambda = 0.3;
n = lambda*N;
alpha = 0.05;

k = 5;
A = 1000;
B = 1000;

d = 2;


powerE = zeros(1,length(N));
powerK = zeros(1,length(N));

% qind = 3;
% pind = 2;
% i = 10;

for qind = 1:length(N)
    S1 = rand(N(qind), d);
    mu = zeros(d,1);
    sig = SPD(d);
    x = mvnrnd(mu,sig,N(qind));
    x1 = x(1:n(qind),:);
    x2 = x((n(qind)+1):N(qind),:);
    a = max(x1);
    b = min(x1);
    ahat = cell(A,1);
    bhat = cell(A,1);
    parfor i = 1:A        
        Boot = bsxfun(@plus, bsxfun(@times, S1, (b - a)), a);
        ahat{i} = max(Boot);
        bhat{i} = min(Boot);
    end
    % Get permutation estimate
    amat= cell2mat(ahat);
    bmat= cell2mat(bhat);
    for j = 1:d
        aA(j) = mean(amat(:,j));
        bA(j) = mean(bmat(:,j));
    end
    parfor pind = 1:B
        S1 = rand(N(qind), d);
        y = bsxfun(@plus, bsxfun(@times, S1, (bA - aA)), aA);
        [rejectK(pind), sK(pind)] = KNNTEST(x2,y,alpha,k);
        rejectE(pind) = etest_mv(x2,y,A,alpha);

    end

    powerE(qind) = mean(rejectE);
    powerK(qind) = mean(rejectK);

end



toc

powerE
powerK

save KvsE_4_16_1.mat
save 4_16_1.mat



figure
hold on
plot(N,powerE,'b')
plot(N,powerK,'r')
hold off
xlabel('n')
ylabel('power')
title("d=2")
legend('Energy','KNN')

%% Figure 2 in Max_document_v5, KvsE with various sample size in
%%multivariate sample space.



clear all
tic



lambda = 0.5;

alpha = 0.05;

k = 5;
A = 10000;
B = 10000;


% KvsE_4_16_2.mat
% n = 50, d = [2 3 4 5]

N = 50; 
d = [2 3 4 5];

%d = [10 20 30 40 50];

n = lambda*N;
powerE = zeros(length(d),1);
powerK = zeros(length(d),1);

% qind = 3;
% pind = 2;
% i = 10;

for qind = 1:length(d)
    
    mu = zeros(d(qind),1);
    sig = SPD(d(qind));
    x = mvnrnd(mu,sig,N);
    x1 = x(1:(1-lambda)*N,:);
    x2 = x(((1-lambda)*N+1):N,:);
    a = max(x1);
    b = min(x1);
    ahat = cell(A,1);
    bhat = cell(A,1);
    parfor i = 1:A
        S1 = rand(N, d(qind));
        Boot = bsxfun(@plus, bsxfun(@times, S1, (b - a)), a);
        ahat{i} = max(Boot);
        bhat{i} = min(Boot);
    end
    % Get permutation estimate
    amat= cell2mat(ahat);
    bmat= cell2mat(bhat);
    parfor j = 1:d(qind)
        aA(j) = mean(amat(:,j));
        bA(j) = mean(bmat(:,j));
    end
    parfor pind = 1:B
        S1 = rand(N, d(qind));
        y = bsxfun(@plus, bsxfun(@times, S1, (bA - aA)), aA);
        [rejectK(pind), sK(pind)] = KNNTEST(x2,y,alpha,k);
        rejectE(pind) = etest_v4(x2,y,A,alpha);

    end

    powerE(qind) = mean(rejectE);
    powerK(qind) = mean(rejectK);

end



toc

powerE
powerK

save KvsE_4_16_2.mat
% 
% 
figure
hold on
plot(d,powerE,'b')
plot(d,powerK,'r')
hold off
xlabel('dimension')
ylabel('power')
title("n=50")
legend('Energy','KNN')


%% Figure 3
clear 
tic
k = 5;
A = 10000;
B = 10000;

%n = [50 70 100 150 200];%KvsE_4_16_3.mat
N = 100;
lambda = 0.5;
n = lambda*N;
alpha = 0.05;
d = [5 10 20 50 100];
d = [100 200 300 400 500];



powerE = zeros(length(d),length(N));
powerK = zeros(length(d),length(N));
% cind = 2;
% qind = 3;
% pind = 2;
% i = 10;
for cind = 1:length(d)
for qind = 1:length(N)
    S1 = rand(N(qind), d(cind));
    mu = zeros(d(cind),1);
    sig = SPD(d(cind));
    x = mvnrnd(mu,sig,N(qind));
    x1 = x(1:(1-lambda)*N(qind),:);
    x2 = x(((1-lambda)*N(qind)+1):N(qind),:);
    a = max(x1);
    b = min(x1);
    ahat = cell(A,1);
    bhat = cell(A,1);
    parfor i = 1:A        
        Boot = bsxfun(@plus, bsxfun(@times, S1, (b - a)), a);
        ahat{i} = max(Boot);
        bhat{i} = min(Boot);
    end
    % Get permutation estimate
    amat= cell2mat(ahat);
    bmat= cell2mat(bhat);
    for j = 1:d(cind)
        aA(j) = mean(amat(:,j));
        bA(j) = mean(bmat(:,j));
    end
    for pind = 1:B        
        y = bsxfun(@plus, bsxfun(@times, S1, (bA - aA)), aA);
        [rejectK(pind), sK(pind)] = KNNTEST(x2,y,alpha,k);
        rejectE(pind) = etest_v4(x2,y,A,alpha);

    end

    powerE(cind,qind) = mean(rejectE);
    powerK(cind,qind) = mean(rejectK);

end
end



toc

powerE
powerK

save 4_16_3.mat
