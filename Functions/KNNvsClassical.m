%KNN vs classical tests, univariate
clear
tic


n = 20:20:100;
r = 0.5;
m = r*n;
k = 3;
A = 200;
B = 200;

alpha = 0.05;

% 
% mind = 3;
% i = 2;
% l = 1;
% pind = 4;

for mind = 1:length(n)

    x = trnd(2,n(mind),1);
    x1 = x(1:(1-r)*n(mind),:);
    x2 = x((1-r)*n(mind)+1:n(mind),:);
    n1 = size(x1,1);
    n2 = size(x2,1);
    muhat = mean(x1);
    sighat = cov(x1,1);
    ahat = zeros(A,1);
    bhat = zeros(A,1);


    for pind = 1:B
        parfor i = 1:A
            Boot = normrnd(muhat,sighat,n1,1);
            ahat(i) = mean(Boot);
            bhat(i) = cov(Boot,1);
        end
        % Estimation
        muA = mean(ahat);
        sigA = mean(bhat);
        y = normrnd(muA,sigA,n1,1);

        [rejectK(pind), sK(pind)] = KNNTEST(x2,y,alpha,k);
        rejectKS(pind) = kstest(x);
        rejectAD(pind) = adtest(x);
        rejectCM(pind) = cmtest(x);
        rejectSW(pind) = swtest(x);

    end

    powerK(mind)=mean(rejectK);
    powerKS(mind)=mean(rejectKS);
    powerAD(mind)=mean(rejectAD);
    powerCM(mind)=mean(rejectCM);
    powerSW(mind)=mean(rejectSW);

end
toc
powerK
powerKS
powerAD
powerCM
powerSW

figure
title("KNN vs Classical")
plot(n,powerK,"red")
hold on
plot(n,powerKS,"k")
plot(n,powerAD,"b")
plot(n,powerCM,'green')
plot(n,powerSW,'magenta')
legend("KNN","KS","AD","CM","SW")
hold off
xlabel("sample size");
ylabel("power");



