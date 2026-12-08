%KNN test vs Energy test when dimension of the sample space is 3. 
clear
tic
load alpha.mat
n = 100;
m = 1.5*n;
k = 3;
d = 3;
r = 5;
A = 500;
B = 200;
C = 100;

%KNNvsE_9_3_2022_1.mat
mu = [0 0 5];
sig = [1 0 0;0 15 0;0 0 1];

%KNNvsE_9_3_2022_2.mat
mu = [2 2 2];
sig = eye(3);

%KNNvsE_9_3_2022_3.mat
mu = [1 1 1];
sig = [6 0 0;0 8 0;0 0 3];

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
% 
%     Mpgx1 = median(power1);
%     Mpgx2 = median(power2);
%     Mpgx3 = median(power3);
%     Mpgx4 = median(power4);
%     Mpgx5 = median(power5);
%     MPGX = [Mpgx1 Mpgx2 Mpgx3 Mpgx4 Mpgx5];
%     MPGX

save KNNvsE_9_3_2022_3.mat
mean(power)
mean(powerE)
