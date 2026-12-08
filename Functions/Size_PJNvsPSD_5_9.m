%Size test for PJN vs PSD

clear
tic

n = [100 200 500 1000];
r = 0.5;
m = r*n;
alpha = 0.05;
k = 5;
A = 1000;
B = 1000;

mu = [0 0 1];

K = 5;

alpha = 0.05;

sK=zeros(1,B);


rejectK = zeros(1,B);
mind = 3;
i = 2;
l = 1;
pind = 4;

for mind = 1:length(n)

    x = powerspherernd2(mu,K,n(mind));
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


figure
plot(n,powerK,"b")
hold on
plot(n,powerE,"g")
xlabel('sample size')
ylabel('power')
ylim([0,0.2])
t1 = [100 1000];
t2 = [alpha alpha];
pl = line(t1,t2);
pl.Color = 'red';
hold off
legend("KNN","Energy","significance level")

save Size_PJNvsPSD_5_9_1.mat