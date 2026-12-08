%multivariate case study of KNN UI test.
%x from mvn, y from multivariate uniform,
%Alternative case.
%Time cost

clear all
tic




n = 100;

m = 2.*n;
alpha = 0.05;

k = 5;
B = 2000;
r = 50;
d = 5:10:45;






rejectE = zeros(1,B);
reject = zeros(1,r);

sK=zeros(1,r);

RMax = zeros(1,B);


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

        RMax(pind) = (max(sK)>=norminv((1-alpha)^(1/r),0,1));
        




    end

    powerM(qind) = mean(RMax);
    
end

toc
%time cost = 4217.61s
%%
%multivariate case study of energy test.
%x from mvn, y from multivariate uniform,
%Alternative case.
%Time cost
clear all
tic




n = 100;

m = 2.*n;
alpha = 0.05;


A = 2000;
B = 2000;

d = 5:10:45;








powerE = zeros(1,length(d));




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

        rejectE(pind) = etest_mv(x,y,A,alpha);
      




    end
    powerE(qind) = mean(rejectE);

    
end

toc

%time cost = 2984.375s

