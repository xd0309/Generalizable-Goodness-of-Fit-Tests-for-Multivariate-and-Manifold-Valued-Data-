%%Figure 1 in Max_document_v5, KvsE with various sample size in
%%multivariate sample space.

clear all
tic

n = 50;%KvsE_Max_10_27_1.mat
n = 100;%KvsE_Max_10_27_2.mat
r = [1 10 20 50];
m = 2.*n;
alpha = 0.05;

k = 5;
A = 2000;
B = 2000;

d = [2 3 4 5];


powerE = zeros(length(d),length(r));
powerM = zeros(length(d),length(r));


for cind = 1:length(r)
for qind = 1:length(d)


    for pind = 1:B
        mu = rand(d(qind),1);
        sig = SPD(d(qind));

        x = mvnrnd(mu,sig,n);
        %x = unifrnd(0,1,n,P(mind));
        %         muhat=mean(x);
        %         sighat=cov(x,1);
        a = max(x);
        b = min(x);
        for rind = 1:r(cind)
            y{rind} = unifrnd(max(b),max(a),m,d(qind));
            [reject(rind) sK(rind)] = KNNTEST(x,y{rind},alpha,k);

        end
        rejectE(pind) = etest_mv(x,y{1},A,alpha);
        RMax(pind) = (max(sK)>=norminv((1-alpha)^(1/r(cind)),0,1));





    end
        powerE(qind,cind) = mean(rejectE);
    powerM(qind,cind) = mean(RMax);  

end


end
toc

powerE
powerM

save KvsE_Max_10_27_2.mat


% 
% 
    E = powerE(:,3);
    r1 = powerM(:,1);
    r10 = powerM(:,2);
    r20 = powerM(:,3);
    r50 = powerM(:,4);
    
    figure
    hold on
    plot(d,E,'b')
    plot(d,r1,'r')
    plot(d,r10,'k')
    plot(d,r20,'g')
    plot(d,r50,'m')
    hold off
    xlabel('dimension')
    ylabel('power')
    legend('Energy','r=1','r=10','r=20','r=50')