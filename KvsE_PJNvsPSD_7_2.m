%Section 4.3, Table 4, Case 1.
clear
tic
%n = 300;%NNT_PJNvsPSD_5_25_1.mat
n = 200;%NNT_PJNvsPSD_5_25_2.mat
m = 1.5*n;
alpha = 0.05;
k = 3;

B = 2000;
A = 1000;

r = [1 10 20 50];

mu = [2 2 2];%PJNvsPSD_4_26_8.mat



sig = eye(3);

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


for mind = 1:length(r)

    x = projnormrnd(mu,sig,n);
    [muhat khat] = powerspheremle(x);


    for pind = 1:B
        for rind = 1:r(mind)

            y{rind}= powerspherernd2(muhat,khat,n);

            [reject(rind) sK(rind)] = KNNTEST(x,y{rind},alpha,k);

        end
         [rejectE(pind)] = etest_mv(x,y{1},A,alpha);
        RMax(pind) = (max(sK)>=norminv((1-alpha)^(1/r(mind)),0,1));
    end

    powerE(mind) = mean(rejectE); 
    powerMax(mind)=mean(RMax);

end
toc


%
% [xs ys zs]=sphere(50);
% figure
% surf(xs,ys,zs,'EdgeColor','none')
% axis equal
% colormap graybvc
%
%
% hold on
% % plot3(x(:,1),x(:,2),x(:,3),'.','MarkerFaceColor','red')
% plot3(y1(:,1),y1(:,2),y1(:,3),'.','MarkerFaceColor','red')
% hold off

    figure
    hold on
    plot(r,powerE,'b')
    plot(r,powerMax,'r')
    xlabel('r')
    ylabel('power')
    legend('KNN','MAX')


save KvsE_PJNvsPSD_7_2_1.mat
%%
%Section 4.3, Table 4, Case 2.
clear
tic
%n = 200;%KvsE_PJNvsPSD_7_2_2.mat
n = 1000;% KvsE_PJNvsPSD_7_2_3.mat
m = 1.5*n;
alpha = 0.05;
k = 3;

B = 2000;
A = 1000;

r = [1 10 20 50];

mu = [1 1 1];%this mu here is confusing because in the paper I write mu = [0 0 2], but in the matlab file it is [1 1 1], I decide to do both and have a look
%mu = [0 0 2];%mu = [1 1 1] get some unstable power performance which is not what I want, try this new mu.
sig = [6 0 0;0 8 0;0 0 3];

alpha = 0.05;
alpha2 = 0.2236068;
alpha3 = 0.13535;
alpha4 = 0.248605;
alpha5 = 0.189255;

sK1=zeros(1,B);
sK2=zeros(1,B);
sK3=zeros(1,B);
sK4=zeros(1,B);dxsds
sK5=zeros(1,B);

RejectK2 = zeros(1,B);
RejectK3 = zeros(1,B);
RejectK4 = zeros(1,B);
RejectK5 = zeros(1,B);


for mind = 1:length(r)

    x = projnormrnd(mu,sig,n);
    [muhat khat] = powerspheremle(x);


    for pind = 1:B
        for rind = 1:r(mind)

            y{rind}= powerspherernd2(muhat,khat,n);

            [reject(rind) sK(rind)] = KNNTEST(x,y{rind},alpha,k);

        end
       
        [rejectE(pind)] = etest_mv(x,y{1},A,alpha);
        RMax(pind) = (max(sK)>=norminv((1-alpha)^(1/r(mind)),0,1));
    end

    powerE(mind)=mean(rejectE);
    powerMax(mind)=mean(RMax);

end
toc


    figure
    hold on
    plot(r,powerE,'b')
    plot(r,powerMax,'r')
    xlabel('r')
    ylabel('power')
    legend('Energy','MAX')

powerE
powerMax
save KvsE_PJNvsPSD_7_2_3.mat

%%
%Section 4.3, Table 4, Case 3.
clear
tic
n = 200;%NNT_PJNvsPSD_5_25_3_redo.mat
%n = 300;% Unsatable power may because of the sample size. So I enlarge n.
m = 1.5*n;
alpha = 0.05;
k = 3;
B = 2000;
A = 1000;

r = [1 10 20 50];

mu = [0 0 5];%this mu here is confusing because in the paper I write mu = [0 0 2], but in the matlab file it is [1 1 1], I decide to do both and have a look
%mu = [0 0 2];%mu = [1 1 1] get some unstable power performance which is not what I want, try this new mu.
sig = [1 0 0;0 15 0;0 0 1];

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


for mind = 1:length(r)

    x = projnormrnd(mu,sig,n);
    [muhat khat] = powerspheremle(x);


    for pind = 1:B
        for rind = 1:r(mind)

            y{rind}= powerspherernd2(muhat,khat,n);

            [reject(rind) sK(rind)] = KNNTEST(x,y{rind},alpha,k);

        end
         [rejectE(pind)] = etest_mv(x,y{1},A,alpha);
        RMax(pind) = (max(sK)>=norminv((1-alpha)^(1/r(mind)),0,1));
    end

    powerE(mind)=mean(rejectE);
    powerMax(mind)=mean(RMax);

end
toc


    figure
    hold on
    plot(r,powerE,'b')
    plot(r,powerMax,'r')
    xlabel('r')
    ylabel('power')
    legend('Energy','MAX')

powerE
powerMax
save KvsE_PJNvsPSD_7_2_4.mat


