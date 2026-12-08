%multivariate case study of energy test vs KNN test.
%x from mvn, y from multivariate uniform,
%Alternative case.
%With respect to the dimension

clear all
tic




n = 100;

m = 2.*n;
alpha = 0.05;

k = 5;
A = 2000;
B = 2000;
r = 50;
%d = 5:10:45;%KvsE_Max_8_5_1.mat
d = 50:10:100;%KvsE_Max_8_5_2.mat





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
        




    end
    powerE(qind) = mean(rejectE);
    powerM(qind) = mean(RMax);
    
end

toc

powerE
powerM

save KvsE_Max_8_5_2.mat

d =[5 15 25 35 45 50 60 70 80 90 100];
E = [0.7965 1 1 1 1 1 1 1 1 1 1];
M = [0.9765 0.9945 0.9990 0.9985 0.9985 0.8715 0.8385 0.8225 0.8215 0.8295 0.8145];
figure
hold on
plot(d,E,'b')
plot(d,M,'r')
hold off
xlabel('dimension')
ylabel('power')
legend('Energy','UI')

%%
%multivariate case study of energy test vs KNN test.
%x from mvn, y from multivariate uniform,
%Alternative case.
%With respect to the dimension

clear all
tic




n = 100;

m = 2.*n;
alpha = 0.05;

k = 5;
B = 2000;
%d = 5:10:45;%KvsE_Max_8_5_1.mat
d = 50:10:100;%KvsE_Max_8_5_2.mat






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
        y = unifrnd(max(b),max(a),m,d(qind));
        Reject(pind) = KNNTEST(x,y,alpha,k);




    end

    power(qind) = mean(Reject);

end

toc

power

save KvsE_Max_8_5_3.mat

figure
hold on
plot(d,powerE,'b')
plot(d,powerM,'r')
hold off
xlabel('dimension')
ylabel('power')
legend('Energy','UI')



