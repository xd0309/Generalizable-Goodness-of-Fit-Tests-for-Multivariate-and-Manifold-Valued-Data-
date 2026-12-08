

%multivariate case study of energy test vs KNN Union-Intersection test.
%x from mvn, y from multivariate uniform,
%Alternative case.
%Small sample size:n1 = 10;

clear all
tic


n = 10;
r = 1;%KvsE_Max_8_4_1.mat
r = 10;%KvsE_Max_8_4_2.mat
r = 20;%KvsE_Max_8_4_3.mat
r = 50;%%KvsE_Max_8_4_4.mat
r = 100;
m = 2.*n;
alpha = 0.05;


k = 5;
A = 2000;
B = 2000;

d = [2 3 4 5];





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

save KvsE_Max_8_4_4.mat
 
% E = [0.2020 0.4525 0.6530 0.7960];
% r1 = [0.1505 0.3065 0.4625 0.6000];
% r10 = [0.2275 0.4390 0.6590 0.7775]; 
% r20 = [0.2380 0.4095 0.5635 0.6965];
% r50 = [0.2705 0.4385 0.5785 0.7170];
% figure
% hold on
% plot(d,powerE,'b')
% plot(d,powerM,'r')
% % plot(d,MpgxK1,'k')
% xlabel('dimension')
% ylabel('power')
% legend('Energy','KNN')
%%
%Small sample size:n1 = 20;
clear all
tic


n = 20;
r = 1;%KvsE_Max_8_4_5.mat
r = 10;%KvsE_Max_8_4_6.mat
r = 20;%KvsE_Max_8_4_7.mat
r = 50;%%KvsE_Max_8_4_8.mat
m = 2.*n;
alpha = 0.05;


k = 5;
A = 2000;
B = 2000;

d = [2 3 4 5];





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

save KvsE_Max_8_4_8.mat

% E = [0.3225 0.5595 0.7320 0.8545];
% r1 = [0.2485 0.3795 0.4975 0.5980];
% r10 = [0.3680 0.5855 0.6460 0.7275];
% r20 = [0.4080 0.5330 0.6555 0.7455];
% r50 = [0.4185 0.5780 0.6685 0.7770];

%%
clear all
tic


n = 30;%KvsE_Max_8_4_9.mat
n = 50;%KvsE_Max_8_4_10.mat
n = 100;%KvsE_Max_8_4_11.mat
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

save KvsE_Max_8_4_11.mat

E = [0.7310 0.8735 0.9395 0.9780];
r1 = [0.7300 0.8565 0.8805 0.9130];
r10 = [0.8640 0.9315 0.9595 0.9645];
r20 = [0.8875 0.9485 0.9625 0.9755];
r50 = [0.9010 0.9655 0.9775 0.9770];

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
