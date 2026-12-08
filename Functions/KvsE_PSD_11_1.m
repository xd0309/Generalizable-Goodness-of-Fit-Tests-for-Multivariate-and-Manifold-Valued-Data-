%KNN test vs Energy test when dimension of the sample space is 4.
clear
tic

k = 3;
A = 100;
B = 100;
lambda = 0.7;
N = [50 100 150 200];
alpha = 0.05;


%Case 1: KvsE_PSD_11_1_1.mat
mu = [2 2 2];
sig = eye(3);

%Case 2: KvsE_PSD_11_1_2.mat

mu = [1 1 1];
sig = [6 0 0;0 8 0;0 0 3];


%Case 3: KvsE_PSD_11_1_3.mat
mu = [0 0 5];
sig = [1 0 0;0 15 0;0 0 1];




 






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
save KvsE_PSD_11_1_3.mat
