%multivariate case study of energy test vs KNN test.
%x from mvn, y from multivariate uniform,
%Alternative case.

clear all
tic
ticBytes(gcp);



n = 10;
m = 2.*n;
alpha = 0.05;
alpha2 = 0.2236068;
alpha3 = 0.13535;
alpha4 = 0.248605;
alpha5 = 0.189255;
alpha6 = 0.271338;
alpha7 = 0.225322;
alpha8 = 0.289241;
alpha9 = 0.251368;
k = 3;
A = 500;
B = 100;
C = 100;
d = [2 3 4 5];%KvsE_XmvnYunif_4_21_1.mat
%d = [20 30 40];%KvsE_XmvnYunif_4_20_2.mat
%d = [20 22 24 26 28 30];%KvsE_XmvnYunif_4_20_3.mat
%d = [22 23 24 25];%KvsE_XmvnYunif_4_20_4.mat
mu = rand(max(d));
sig = SPD(max(d));



rejectE = zeros(1,B);
rejectK1 = zeros(1,B);
rejectK2 = zeros(1,B);
rejectK3 = zeros(1,B);
rejectK4 = zeros(1,B);
rejectK5 = zeros(1,B);
sK1=zeros(1,B);
sK2=zeros(1,B);
sK3=zeros(1,B);
sK4=zeros(1,B);
sK5=zeros(1,B);
RejectK1 = zeros(1,B);
RejectK2 = zeros(1,B);
RejectK3 = zeros(1,B);
RejectK4 = zeros(1,B);
RejectK5 = zeros(1,B);
powerE = zeros(1,B); 
powerK1 = zeros(1,B); 
powerK5 = zeros(1,B); 

for qind = 1:length(d)
    for cind = 1:C

        x = mvnrnd(mu(1:d(qind)),sig(1:d(qind),1:d(qind)),n,d(qind));
        a=min(x);
        b=max(x);
        
        parfor pind = 1:B
            y1 = zeros(m,d(qind));
            y2 = zeros(m,d(qind));
            y3 = zeros(m,d(qind));
            y4 = zeros(m,d(qind));
            y5 = zeros(m,d(qind));
            for r = 1:d(qind)
                y1(:,r) = unifrnd(a(r),b(r),m,1);
                y2(:,r) = unifrnd(a(r),b(r),m,1);
                y3(:,r) = unifrnd(a(r),b(r),m,1);
                y4(:,r) = unifrnd(a(r),b(r),m,1);
                y5(:,r) = unifrnd(a(r),b(r),m,1);
            end
            [rejectE(pind)] = etest_mv(x,y1,A,alpha);
            %         [rejectN(pind)] = NNTEST_bif(x,y,alpha);
            [rejectK1(pind),sK1(pind)] = KNNTEST(x,y1,alpha,k);
            [rejectK2(pind),sK2(pind)] = KNNTEST(x,y2,alpha,k);
            [rejectK3(pind),sK3(pind)] = KNNTEST(x,y3,alpha,k);
            [rejectK4(pind),sK4(pind)] = KNNTEST(x,y4,alpha,k);
            [rejectK5(pind),sK5(pind)] = KNNTEST(x,y5,alpha,k);
            sK(pind,:) = [sK1(pind) sK2(pind) sK3(pind) sK4(pind) sK5(pind)];
%             
            RejectK2(pind) = sum([sK1(pind),sK2(pind)]>norminv(1-alpha2,0,1)) >= 2;
            RejectK3(pind) = sum([sK1(pind),sK2(pind),sK3(pind)]>norminv(1-alpha3,0,1)) >= 2;
            RejectK4(pind) = sum([sK1(pind),sK2(pind),sK3(pind),sK4(pind)]>norminv(1-alpha4,0,1)) >= 3;
            RejectK5(pind) = sum([sK1(pind),sK2(pind),sK3(pind),sK4(pind),sK5(pind)]>norminv(1-alpha5,0,1)) >= 3;
        end
        powerE(cind) = sum(rejectE)/B;
        powerK1(cind) = sum(rejectK1)/B;
        %     powerK2(cind) = sum(RejectK2)/B;
        %     powerK3(cind) = sum(RejectK3)/B;
        %     powerK4(cind) = sum(RejectK4)/B;
        powerK5(cind) = sum(RejectK5)/B;
    end
    MpgxE(qind) = mean(powerE);
    MpgxK1(qind) = median(powerK1);
    MpgxK5(qind) = median(powerK5);
end
tocBytes(gcp)
toc
%save KvsE_XmvnYunif_4_20_4.mat
% d = [20 22 23 24 25 26 28 30];
% MpgxE = [1 1 1 1 1 1 1 1];
% MpgxK1 = [1 1 0.89 0.34 0.02 0 0 0];
% MpgxK5 = [1 1 1 0.81 0.02 0 0 0];
save KvsE_XmvnYunif_4_21_1_modify.mat
figure
hold on
plot(d,MpgxE,'b')
plot(d,MpgxK5,'r')
% plot(d,MpgxK1,'k')
xlabel('dimension')
ylabel('power')
legend('Energy','KNN')
%d = [23 25]
%MpgxE = [1 1]
%MpgxK1 = [0.89 0.02]
%mpgxK5 = [1 0.02]
