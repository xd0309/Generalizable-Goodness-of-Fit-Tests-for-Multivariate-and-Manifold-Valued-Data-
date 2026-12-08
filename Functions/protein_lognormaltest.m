clear all;
load SPDproteins.mat;
tic
%df = 5:10:25;


alpha = 0.05;
alpha2 = 0.2236068;
alpha3 = 0.13535;
alpha4 = 0.248605;
alpha5 = 0.1893;
pind = 1;
k = 1;

% Only need to change the dataset in the next line.  All sample sizes will
% now be adjusted accordingly.
X=AMP;

% When X=GLC, delete observation 26.  It is not a posdef matrix because the
% atoms used to form it lie in a plane, not in 3D.
X(:,:,26)=[];
% Comment the above line out whenever X is not GLC
 
n=size(X,3);
m = fix(1.5*n);
U=zeros(3,3,n);
V=zeros(n,6);
Xv=zeros(n,6);

for ind = 1:n
    U(:,:,ind) = logm(X(:,:,ind));
    V(ind,:) = vecd3(U(:,:,ind));
    Xv(ind,:) = vecd3(X(:,:,ind));
end

muhat = mean(V);
sigmahat = cov(V,1);

S1 = mvnrnd(muhat,sigmahat,m);
S2 = mvnrnd(muhat,sigmahat,m);
S3 = mvnrnd(muhat,sigmahat,m);
S4 = mvnrnd(muhat,sigmahat,m);
S5 = mvnrnd(muhat,sigmahat,m);


R1 = dataexp33(S1);
R2 = dataexp33(S2);
R3 = dataexp33(S3);
R4 = dataexp33(S4);
R5 = dataexp33(S5);



R1v=zeros(m,6);
R2v=zeros(m,6);
R3v=zeros(m,6);
R4v=zeros(m,6);
R5v=zeros(m,6);
for ind = 1:m
    R1v(ind,:) = vecd3(R1(:,:,ind));
    R2v(ind,:) = vecd3(R2(:,:,ind));
    R3v(ind,:) = vecd3(R3(:,:,ind));
    R4v(ind,:) = vecd3(R4(:,:,ind));
    R5v(ind,:) = vecd3(R5(:,:,ind));
end

% Perform the test for the actual observed data
[reject1(pind) s1(pind)] = KNNTEST(Xv,R1v,alpha,k);
[reject2(pind) s2(pind)] = KNNTEST(Xv,R2v,alpha,k);
[reject3(pind) s3(pind)] = KNNTEST(Xv,R3v,alpha,k);
[reject4(pind) s4(pind)] = KNNTEST(Xv,R4v,alpha,k);
[reject5(pind) s5(pind)] = KNNTEST(Xv,R5v,alpha,k);

% if sum([s1(pind),s2(pind)]>norminv(1-alpha2,0,1))<2
%     Reject2(pind) = 0;
% else
%     Reject2(pind) = 1;
% end
% if sum([s1(pind),s2(pind),s3(pind)]>norminv(1-alpha3,0,1))<2
%     Reject3(pind) = 0;
% else
%     Reject3(pind) = 1;
% end
% if sum([s1(pind),s2(pind),s3(pind),s4(pind)]>norminv(1-alpha4,0,1))<3
%     Reject4(pind) = 0;
% else
%     Reject4(pind) = 1;
% end

if sum([s1(pind),s2(pind),s3(pind),s4(pind),s5(pind)]>norminv(1-alpha5,0,1))<3
    Reject5(pind) = 0;
else
    Reject5(pind) = 1;
end

Reject5
[s1 s2 s3 s4 s5]

toc

