clear
tic
n = 300;
m = 1.5*n;
k = 3;
d = 3;
A = 500;
B = 100;
C = 100;

mu = [0 0 0];
sig = eye(d);%PJNvsPSD_7_9_1.mat
sig = [15 0 0;0 1 0;0 0 15];%PJNvsPSD_7_9_2.mat seems good!


            
mu = [0 0 5];
sig = [1 0 0;0 15 0;0 0 1];%PJNvsPSD_11_16_3.mat

mu = [2 2 2];
sig = [1 0 0;0 15 0;0 0 1];%PJNvsPSD_11_16_2.mat
sig = [6 0 0;0 8 0;0 0 3];%PJNvsPSD_11_16_1.mat


alpha = 0.05;
alpha2 = 0.2236068;
alpha3 = 0.13535;
alpha4 = 0.248605;
alpha5 = 0.189255;

sK1=zeros(1,B);
sK2=zeros(1,B);
sK3=zeros(1,B);
sK4=zeros(1,B);
sK5=zeros(1,B);

RejectK2 = zeros(1,B);
RejectK3 = zeros(1,B);
RejectK4 = zeros(1,B);
RejectK5 = zeros(1,B);



    for qind = 1:C
        x = projnormrnd(mu,sig,n);
        [muhat khat] = powerspheremle(x);              
        for pind = 1:B
            y1 = powerspherernd2(muhat,khat,n);
            y2 = powerspherernd2(muhat,khat,n);
            y3 = powerspherernd2(muhat,khat,n);
            y4 = powerspherernd2(muhat,khat,n);
            y5 = powerspherernd2(muhat,khat,n);
            [reject1(pind) sK1(pind)] = KNNTEST(x,y1,alpha,k);
            [reject2(pind) sK2(pind)] = KNNTEST(x,y2,alpha,k);
            [reject3(pind) sK3(pind)] = KNNTEST(x,y3,alpha,k);
            [reject4(pind) sK4(pind)] = KNNTEST(x,y4,alpha,k);
            [reject5(pind) sK5(pind)] = KNNTEST(x,y5,alpha,k);
            [rejectE(pind)] = etest_mv(x,y5,A,alpha);           
            
            
            RejectK2(pind) = sum([sK1(pind),sK2(pind)]>norminv(1-alpha2,0,1)) >= 2;
            RejectK3(pind) = sum([sK1(pind),sK2(pind),sK3(pind)]>norminv(1-alpha3,0,1)) >= 2;
            RejectK4(pind) = sum([sK1(pind),sK2(pind),sK3(pind),sK4(pind)]>norminv(1-alpha4,0,1)) >= 3;
            RejectK5(pind) = sum([sK1(pind),sK2(pind),sK3(pind),sK4(pind),sK5(pind)]>norminv(1-alpha5,0,1)) >= 3;
        end
        
        power1(qind) = sum(reject1)/B;
        power2(qind) = sum(RejectK2)/B;
        power3(qind) = sum(RejectK3)/B;
        power4(qind) = sum(RejectK4)/B;
        power5(qind) = sum(RejectK5)/B;
        powerE(qind) = sum(rejectE)/B;
    end

toc

% figure
%  
% plot(power1)
% hold on
% plot(power2)
% plot(power3)
% plot(power4)
% plot(power5)
% hold off
% legend('power1','power2','power3','power4','power5')
% ylabel('power')

    Mpgx1 = median(power1);
    Mpgx2 = median(power2);
    Mpgx3 = median(power3);
    Mpgx4 = median(power4);
    Mpgx5 = median(power5);
    MpgxE = mean(powerE);
    MPGX = [Mpgx1 Mpgx2 Mpgx3 Mpgx4 Mpgx5 MpgxE];
    MPGX

 save PJNvsPSD_11_16_1.mat