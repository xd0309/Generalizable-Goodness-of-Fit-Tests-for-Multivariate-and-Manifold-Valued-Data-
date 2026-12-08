%KNN test vs Energy test when dimension of the sample space is 4. 
clear
tic

load alpha.mat
n = 300;
m = 1.5*n;
k = 3;
r = 5;
A = 500;
B = 200;
C = 100;

d = 3;%KNNvsE_9_5_2022_1.mat
%d = 4;%KNNvsE_9_5_2022_2.mat
%d = 5;%KNNvsE_9_5_2022_3.mat
d = 10;%KNNvsE_9_5_2022_4.mat
d = 20;%KNNvsE_9_5_2022_5.mat
d = 30;%KNNvsE_9_5_2022_6.mat
mu = ones(1,d);
sig = SPD(d);


RejectK2 = zeros(1,B);
RejectK3 = zeros(1,B);
RejectK4 = zeros(1,B);
RejectK5 = zeros(1,B);
qind = 2;
pind = 3;
x = zeros(n,d);
y = cell(r,1);


    for qind = 1:C
        x = projnormrnd(mu,sig,n);
        [muhat khat] = powerspheremle(x);              
        for pind = 1:B
            for rind = 1:r
            y{rind} = powerspherernd2(muhat,khat,n);           
            [reject(rind,pind) sK(rind,pind)] = KNNTEST(x,y{rind},alpha(1,1),k);     
            end
            [rejectE(pind)] = etest_mv(x,y{1},A,alpha(1,1));
            RejectK(pind) = sum(sK(:,pind)>norminv(1-alpha(1,r),0,1))>=(fix(r/2)+1);
        end
    
        power(qind) = sum(RejectK)/B;
        powerE(qind) = sum(rejectE)/B;        
     
    end

toc

 mean(power)
 mean(powerE)
 save KNNvsE_9_5_2022_6.mat
