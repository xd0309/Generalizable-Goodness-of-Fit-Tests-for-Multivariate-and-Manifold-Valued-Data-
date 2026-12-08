


%for i = 1:Q
%X(:,:,i) = [AMP(:,:,1) ATP(:,:,1) FAD(:,:,1) FMN(:,:,1) HEM(:,:,1) NAD(:,:,1) PO4(:,:,1)];
%end

%When dealing with data set GLC, taking function logm produces complex values.
clear all;
tic

k = 3;
B = 50;
n = 30;
m = 30;
P = 1:2:21;
% mind = 2;
% pind = 2;
alpha = 0.05;

tic
% ticBytes(gcp);
for mind = 1:length(P)

        x = unifrnd(0,1,n,P(mind));
        muhat=mean(x);
        sighat=cov(x,1);

        parfor pind=1:B

            y = mvnrnd(muhat,sighat,m);

            [reject1(pind) s1(pind)] = KNNTEST_d(x,y,alpha,k,1);
            [reject2(pind) s2(pind)] = KNNTEST_d(x,y,alpha,k,2);
            [reject3(pind) s3(pind)] = KNNTEST_d(x,y,alpha,k,3);
            [reject4(pind) s4(pind)] = KNNTEST_d(x,y,alpha,k,4);
            [reject5(pind) s5(pind)] = KNNTEST_d(x,y,alpha,k,5);
            [reject6(pind) s6(pind)] = KNNTEST_d(x,y,alpha,k,6);
            [reject7(pind) s7(pind)] = KNNTEST_d(x,y,alpha,k,7);
            [reject9(pind) s9(pind)] = KNNTEST_d(x,y,alpha,k,9);
        end
            Reject1(mind)=sum(reject1)/B;
            Reject2(mind)=sum(reject2)/B;
            Reject3(mind)=sum(reject3)/B;
            Reject4(mind)=sum(reject4)/B;
            Reject5(mind)=sum(reject5)/B;
            Reject6(mind)=sum(reject6)/B;
            Reject7(mind)=sum(reject7)/B;
            Reject9(mind)=sum(reject9)/B;

end
% tocBytes(gcp)
toc
figure
plot(P,Reject1)
hold on
plot(P,Reject2)
plot(P,Reject3)
plot(P,Reject4)
plot(P,Reject5)
plot(P,Reject6)
plot(P,Reject7)
plot(P,Reject9)
legend("E","w","m","city","cheby","cos","cor")
hold off

