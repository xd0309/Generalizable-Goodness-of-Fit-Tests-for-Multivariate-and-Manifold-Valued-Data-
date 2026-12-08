


%for i = 1:Q
%X(:,:,i) = [AMP(:,:,1) ATP(:,:,1) FAD(:,:,1) FMN(:,:,1) HEM(:,:,1) NAD(:,:,1) PO4(:,:,1)];
%end

%When dealing with data set GLC, taking function logm produces complex values.
clear all;
load SPDproteins.mat;

tic

alpha = 0.05;
A = 2000;


for pind = 1:8
    if pind == 1
        X = AMP;
    elseif pind == 2
        X = ATP;
    elseif pind ==3
        X = FAD;
    elseif pind == 4
        X = FMN;
    elseif pind == 5
        X = GLC ; X(:,:,26) = [];
    elseif pind == 6
        X = HEM;
    elseif pind == 7
        X = NAD;
    else
        X = PO4;
    end

    %X(:,:,26)=[];
    n(pind) = size(X,3);
    m(pind) = fix(2*n(pind));
    k = 5;
    r = 50;
    %     U=zeros(3,3,n);
    %     V=zeros(n,6);
    %     Xv=zeros(n,6);

    for ind = 1:n(pind)
        U(:,:,ind) = logm(X(:,:,ind));
        V(ind,:) = vecd3(U(:,:,ind));
        Xv(ind,:) = vecd3(X(:,:,ind));
    end

    muhat = mean(V);
    sigmahat = cov(V,1);
    S = zeros(m(pind),6,r);
    R = zeros(3,3,m(pind),r);
    Rv = zeros(m(pind),6,r);

    for rind = 1:r

        S(:,:,rind)= mvnrnd(muhat,sigmahat,m(pind));
        R(:,:,:,rind) = dataexp33(S(:,:,rind));

        for ind = 1:m(pind)
            Rv(ind,:,rind) = vecd3(R(:,:,ind,rind));
        end
 

        [reject(rind), s(rind,pind)] = KNNTEST(Xv,Rv(:,:,rind),alpha,k);

    end


    [rejectE(pind), Eorigin(pind), E(pind)] = etest_mv(Xv,Rv(:,:,rind),A,alpha);
    RMax(pind) = max(s(:,pind))>=norminv((1-alpha)^(1/r),0,1);
end

toc

rejectE
Eorigin
E
RMax

 save Protein_11_5_1.mat


figure
g = categorical({'AMP','ATP','FAD','FMN','GLC','HEM','NAD','PO4'});
g = reordercats(g,{'AMP','ATP','FAD','FMN','GLC','HEM','NAD','PO4'});
bar(g,max(s),"b")
CV = norminv((1-alpha)^(1/r),0,1);
hold on
plot(g(1),CV,'*',Color='r')
plot(g(2),CV,'*',Color='r')
plot(g(3),CV,'*',Color='r')
plot(g(4),CV,'*',Color='r')
plot(g(5),CV,'*',Color='r')
plot(g(6),CV,'*',Color='r')
plot(g(7),CV,'*',Color='r')
plot(g(8),CV,'*',Color='r')
hold off


figure
g = categorical({'AMP','ATP','FAD','FMN','GLC','HEM','NAD','PO4'});
g = reordercats(g,{'AMP','ATP','FAD','FMN','GLC','HEM','NAD','PO4'});
bar(g,Eorigin,"b")
hold on
plot(g(1),E(1),'*',Color='r')
plot(g(2),E(2),'*',Color='r')
plot(g(3),E(3),'*',Color='r')
plot(g(4),E(4),'*',Color='r')
plot(g(5),E(5),'*',Color='r')
plot(g(6),E(6),'*',Color='r')
plot(g(7),E(7),'*',Color='r')
plot(g(8),E(8),'*',Color='r')
hold off

