%KNN test vs Energy test when dimension of the sample space is 4.
clear
tic

alpha = 0.05;
n = 200;
m = 2*n;
k = 5;
r = [1 10 20 50];
A = 2000;
B = 2000;


%Case 1: KvsE_PSD_8_24_1.mat
mu = [2 2 2];
sig = eye(3);
%Case 2: KvsE_PSD_8_24_2.mat
mu = [1 1 1];
sig = [6 0 0;0 8 0;0 0 3];

%Case 3: KvsE_PSD_8_24_3.mat
mu = [0 0 5];
sig = [1 0 0;0 15 0;0 0 1];

%Large sample Case 2: KvsE_PSD_8_24_4.mat
n = 1000;
m = 1500;
mu = [1 1 1];
sig = [6 0 0;0 8 0;0 0 3];

%Smaller sample Case 2: KvsE_PSD_8_24_5.mat
n = 200;
m = 1.5.*n;
mu = [1 1 1];
sig = [6 0 0;0 8 0;0 0 3];

%Another smaller sample Case 2: KvsE_PSD_8_24_6.mat
n = 200;
m = 2.*n;
mu = [1 1 1];
sig = [6 0 0;0 8 0;0 0 3];

%Double Check the above Case 2: KvsE_PSD_8_24_7.mat
n = 200;
m = 2.*n;
mu = [1 1 1];
sig = [6 0 0;0 8 0;0 0 3];

%Little larger sample Case 2: KvsE_PSD_8_24_8.mat
n = 300;
m = 1.5.*n;
mu = [1 1 1];
sig = [6 0 0;0 8 0;0 0 3];

%Larger sample Case 2: KvsE_PSD_8_24_9.mat
n = 500;
m = 1.5.*n;
mu = [1 1 1];
sig = [6 0 0;0 8 0;0 0 3];

%Larger sample Case 2: KvsE_PSD_8_24_10.mat
n = 400;
m = 1.5.*n;
mu = [1 1 1];
sig = [6 0 0;0 8 0;0 0 3];

%Larger sample Case 2: KvsE_PSD_8_24_11.mat
n = 600;
m = 1.5.*n;
mu = [1 1 1];
sig = [6 0 0;0 8 0;0 0 3];

%Larger sample Case 2: KvsE_PSD_8_24_12.mat
n = 550;
m = 1.5.*n;
mu = [1 1 1];
sig = [6 0 0;0 8 0;0 0 3];

%Larger sample Case 2: KvsE_PSD_8_24_13.mat
n = 550;
m = 2.*n;
mu = [1 1 1];
sig = [6 0 0;0 8 0;0 0 3];

% mu = ones(1,3);
% sig = SPD(3);

%   
% mu = 2*ones(1,3);
% sig = SPD(3);






for mind = 1:length(r)
    
    y = cell(1,r(mind));
    S = cell(1,r(mind));
    R = cell(1,r(mind));
    Rv = cell(1,r(mind));
    reject = zeros(1,r(mind));
    sK = zeros(1,r(mind));

   
        x = projnormrnd(mu,sig,n);
        [muhat, khat] = powerspheremle(x);
        for pind = 1:B
            for rind = 1:r(mind)
                y{rind} = powerspherernd2(muhat,khat,n);
                [reject(rind),sK(rind)] = KNNTEST(x,y{rind},alpha(1,1),k);

            end
            [rejectE(pind)] = etest_mv(x,y{1},A,alpha(1,1));
            RMax(pind) = max(sK)>=norminv((1-alpha)^(1/r(mind)),0,1);

        end

        powerMax(mind) = mean(RMax);
        powerE(mind) = mean(rejectE);

    
end
toc
powerMax
powerE
save KvsE_PSD_8_24_13.mat
