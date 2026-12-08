%multivariate case study of energy test vs KNN test.
%x from mvn, y from multivariate uniform,
%Alternative case.
%With respect to the dimension

clear all
tic




n = 100;

m = 2.*n;
alpha = 0.05;

k = 5;%KvsE_Max_5_26_2.mat
A = 2000;
B = 2000;
%r = 1000;%KvsE_Max_5_27_1.mat
r = 10;%KvsE_Max_5_27_1_redo.mat
d = 50:5:100;





rejectE = zeros(1,B);
reject = zeros(1,r);

sK=zeros(1,r);

RMax = zeros(1,B);

powerE = zeros(1,length(d));
powerM = zeros(1,length(d));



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
        for rind = 1:r
            y{rind} = unifrnd(max(b),max(a),m,d(qind));
            [reject(rind) sK(rind)] = KNNTEST(x,y{rind},alpha,k);

        end
        rejectE(pind) = etest_mv(x,y{1},A,alpha);
        RMax(pind) = (max(sK)>=norminv((1-alpha)^(1/r),0,1));
        Reject = KNNTEST(x,y{1},alpha,k);




    end
    powerE(qind) = mean(rejectE);
    powerM(qind) = mean(RMax);
    power(qind) = mean(Reject);

end

toc
%save KvsE_XmvnYunif_4_20_4.mat
% d = [20 22 23 24 25 26 28 30];
% MpgxE = [1 1 1 1 1 1 1 1];
% MpgxK1 = [1 1 0.89 0.34 0.02 0 0 0];
% MpgxK5 = [1 1 1 0.81 0.02 0 0 0];
%save KvsE_Max_5_27_1_redo.mat
figurevg
hold on
plot(d,powerE,'b')
plot(d,powerM,'r')
plot(d,power,'g')
% plot(d,MpgxK1,'k')
xlabel('dimension')
ylabel('power')
legend('Energy','KNNmax','KNN')
%d = [23 25]
%MpgxE = [1 1]