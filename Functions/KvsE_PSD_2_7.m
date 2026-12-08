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

%KvsE_PSD_2023_2_7_1.mat
mu = [2 2 2];
sig = eye(3);
%KvsE_PSD_2023_2_7_2.mat
mu = [0 0 2];
sig = [6 0 0;0 8 0;0 0 3];
%KvsE_PSD_2023_2_7_3.mat
mu = [0 0 5];
sig = [1 0 0;0 15 0;0 0 1];
%KvsE_PSD_2023_2_7_4.mat
mu = ones(1,3);
sig = SPD(3);
%KvsE_PSD_2023_2_7_5.mat
mu = 2*ones(1,3);
sig = SPD(3);



x = zeros(n,3);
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

 median(power)
 mean(powerE)
  save KvsE_PSD_2023_2_7_5.mat
