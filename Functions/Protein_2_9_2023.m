


%for i = 1:Q
%X(:,:,i) = [AMP(:,:,1) ATP(:,:,1) FAD(:,:,1) FMN(:,:,1) HEM(:,:,1) NAD(:,:,1) PO4(:,:,1)];
%end

%When dealing with data set GLC, taking function logm produces complex values.
clear all;
load SPDproteins.mat;
load alpha.mat;
tic

k = 3;%Protein_12_11_1.mat
A = 500;

k = 3;%Protein_12_11_2.mat
A = 1000;

k = 5;%Protein_12_11_3.mat
A = 500;

k = 7;%Protein_12_11_4.mat
A = 500;

%k = 9;%Protein_12_11_5.mat
A = 500;

%k = 17;%Protein_12_11_5.mat
A = 5;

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
    
    r = 15;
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
        
        % Perform the test for the actual observed data
        
        
        
        [reject(rind,pind) s(rind,pind)] = KNNTEST(Xv,Rv(:,:,rind),alpha(1,1),k);
        [rejectE(pind),E] = etest_mv(Xv,Rv(:,:,rind),A,alpha(1,1));    
        
        endf
    
    
    %SN(pind) = sum(s(:,pind)>norminv(1-alpha(1,r),0,1));
    %
        if sum(s(:,pind)>norminv(1-alpha(1,r),0,1))<(fix(r/2)+1)
            Reject(pind) = 0;
        else
            Reject(pind) = 1;
        end
end

% SN
% Reject

toc
figure
g1 = 'AMP';
g2 = 'ATP';
g3 = 'FAD';
g4 = 'FMN';
g5 = 'GLC';
g6 = 'HEM';
g7 = 'NAD';
g8 = 'PO4';
g = [g1; g2; g3; g4; g5; g6; g7; g8];
boxplot(s,g)
xlabel('Ligand')
ylabel('Test Statistics')
hold on
t = norminv(1-alpha(1,15))*ones(1,8);
plot(t)
plot(E*ones(1,8))
legend('KNN','Energy')
hold off



%xlabel('AMP','ATP','FAD','FMN','GLC','HEM','NAD','PO4')

% for i = 1:8
%     G(i) = sum(s(:,i)>t(1));
% end
% G


%save Protein_2_9_1.mat
