%Section 4.3, Table 4, Case 1.
clear
tic

%n = [100 200 500 1000];%Power_PJNvsPSD_5_9_1.mat
n = 100;%Power_PJNvsPSD_5_9_4.mat
r = 0.5;
m = r*n;
alpha = 0.05;
k = 1;
A = 1000;
B = 1000;

mu = [2 2 2];

sig = eye(3);

alpha = 0.05;

sK=zeros(1,B);


reject = zeros(1,B);
mind = 3;
i = 2;
l = 1;
pind = 4;

for mind = 1:length(n)

    x = projnormrnd(mu,sig,n(mind));
    x1 = x(1:(1-r)*n(mind),:);
    x2 = x((1-r)*n(mind)+1:n(mind),:);
    n1 = size(x1,1);
    n2 = size(x2,1);
    [muhat, khat] = powerspheremle(x1);
    ahat = cell(A,1);
    bhat = zeros(A,1);
    parfor i = 1:A
        Boot = powerspherernd2(muhat,khat,n(mind));
        [ahat{i}, bhat(i)] = powerspheremle(Boot);
    end
    % Estimation
    amat= cell2mat(ahat);
    muA = mean(amat);
    kA = mean(bhat);

    parfor pind = 1:B

        y = powerspherernd2(muA,kA,m(mind));
       [rejectK(pind), sK(pind)] = KNNTEST(x2,y,alpha,k);
       [rejectE(pind)] = etest_mv(x2,y,A,alpha);


    end

    powerK(mind)=mean(rejectK);
    powerE(mind)=mean(rejectE);

end
toc
powerK
powerE

save Power_PJNvsPSD_5_9_4.mat
%% Section 4.3, Table 4, Case 2.
clear
tic

%n = [100 200 500 1000];%Power_PJNvsPSD_5_9_2.mat
n = 100;%Power_PJNvsPSD_5_9_5.mat
r = 0.5;
m = r*n;
alpha = 0.05;
k = 5;
A = 1000;
B = 1000;

mu = [1 1 1];

sig = [6 0 0;0 8 0;0 0 3];

alpha = 0.05;

sK=zeros(1,B);


reject = zeros(1,B);
mind = 3;
i = 2;
l = 1;
pind = 4;

for mind = 1:length(n)

    x = projnormrnd(mu,sig,n(mind));
    x1 = x(1:(1-r)*n(mind),:);
    x2 = x((1-r)*n(mind)+1:n(mind),:);
    n1 = size(x1,1);
    n2 = size(x2,1);
    [muhat, khat] = powerspheremle(x1);
    ahat = cell(A,1);
    bhat = zeros(A,1);
    for i = 1:A
        Boot = powerspherernd2(muhat,khat,n(mind));
        [ahat{i}, bhat(i)] = powerspheremle(Boot);
    end
    % Estimation
    amat= cell2mat(ahat);
    muA = mean(amat);
    kA = mean(bhat);

    for pind = 1:B

        y = powerspherernd2(muA,kA,m(mind));
       [rejectK(pind), sK(pind)] = KNNTEST(x2,y,alpha,k);
       [rejectE(pind)] = etest_mv(x2,y,A,alpha);

    end


    powerK(mind)=mean(rejectK);
    powerE(mind)=mean(rejectE);

end
toc
powerK
powerE

save Power_PJNvsPSD_5_9_5.mat

%% Section 4.3, Table 4, Case 3.
clear
tic

%n = [100 200 500 1000];%Power_PJNvsPSD_5_9_3.mat
n = 100;%Power_PJNvsPSD_5_9_6.mat
r = 0.5;
m = r*n;
alpha = 0.05;
k = 1;
A = 1000;
B = 1000;

mu = [0 0 5];
sig = [1 0 0;0 15 0;0 0 1];


alpha = 0.05;

sK=zeros(1,B);


reject = zeros(1,B);
mind = 3;
i = 2;
l = 1;
pind = 4;

for mind = 1:length(n)

    x = projnormrnd(mu,sig,n(mind));
    x1 = x(1:(1-r)*n(mind),:);
    x2 = x((1-r)*n(mind)+1:n(mind),:);
    n1 = size(x1,1);
    n2 = size(x2,1);
    [muhat, khat] = powerspheremle(x1);
    ahat = cell(A,1);
    bhat = zeros(A,1);
    for i = 1:A
        Boot = powerspherernd2(muhat,khat,n(mind));
        [ahat{i}, bhat(i)] = powerspheremle(Boot);
    end
    % Estimation
    amat= cell2mat(ahat);
    muA = mean(amat);
    kA = mean(bhat);

    for pind = 1:B

        y = powerspherernd2(muA,kA,n(mind));
       [rejectK(pind), sK(pind)] = KNNTEST(x2,y,alpha,k);
       [rejectE(pind)] = etest_mv(x2,y,A,alpha);


    end

    powerK(mind)=mean(rejectK);
    powerE(mind)=mean(rejectE);

end
toc
powerK
powerE
save Power_PJNvsPSD_5_9_6.mat
