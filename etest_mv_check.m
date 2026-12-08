function [reject] = etest_mv(x,y,A,alpha)
%Get original E stat
n = length(x); %size of original sample
m = length(y); %size of simulation sample
w = [x;y]; %combine two samples
D = zeros(n+m,n+m);%Get distances between every observation
% for i = 1:n+m
%     for j = i+1:n+m
%         D(i,j) = abs(w(i)-w(j));
%     end
% end
D=squareform(pdist(w));
% D=D+D';



Dsum = sum(sum(D)); 
Dx = D(1:n,1:n);%Get distances between original sample
Dxsum = sum(sum(Dx)); 
Dy = D(n+1:n+m,n+1:n+m);%Get distances between simulation sample
Dysum = sum(sum(Dy)); 
Dxysum = (Dsum-Dxsum-Dysum)/2; %distances between original sample and simulation sample
Eorigin = 2.*Dxysum/(m.*n)-Dxsum/(n.^2)-Dysum/(m.^2); %original E stat

%Permutation part
Eperm=zeros(A,1);
%obsnew = zeros(A,1);



% obsnew = randperm(n+m);
% 
% Di=D(obsnew,obsnew);
% 
% Dsumi = sum(sum(Di));
% Dxi = Di(1:n,1:n);%Get distances between original sample
% Dxsumi = sum(sum(Dxi));
% Dyi = Di(n+1:n+m,n+1:n+m);%Get distances between simulation sample
% Dysumi = sum(sum(Dyi));
% Dxysumi = (Dsumi-Dxsumi-Dysumi)/2;
% Eperm(1) = 2.*Dxysumi/(m.*n)-Dxsumi/(n.^2)-Dysumi/(m.^2);

tic
A1=3*A;

pi1=randi(n-1,1,A1); %generate random transposition indices in group 1
pi2=n+randi(m-1,1,A1); %generate random transposition indices in group 2


for i=1:A1
    
    if mod(i,200)==1
        obsnew = randperm(n+m);
        Di=D(obsnew,obsnew);
        Dsumi = sum(sum(Di));
        Dxi = Di(1:n,1:n);%Get distances between original sample
        Dxsumi = sum(sum(Dxi));
        Dyi = Di(n+1:n+m,n+1:n+m);%Get distances between simulation sample
        Dysumi = sum(sum(Dyi));
        Dxysumi = (Dsumi-Dxsumi-Dysumi)/2;
        Eperm(i) = 2.*Dxysumi/(m.*n)-Dxsumi/(n.^2)-Dysumi/(m.^2);
    else
        
        xst=pi1(i);
        yst=pi2(i);
        
        
        dxyst=sum(Di(yst,1:n))*(1/n^2-1/(n*m));
        dxxst=sum(Di(xst,1:n))*(1/(n*m)-1/n^2);
        dyxst=sum(Di(xst,(n+1):(n+m)))*(1/m^2-1/(n*m));
        dyyst=sum(Di(yst,(n+1):(n+m)))*(1/(n*m)-1/m^2);
        
        %Eperm(i)=Eperm(i-1)+(2/n^2)*(dxyst-dxxst)+(2/m^2)*(dyxst-dyyst);
        Eperm(i)=Eperm(i-1)+dxyst+dxxst+dyxst+dyyst;
        lab=1:(n+m);
        lab(xst)=yst;
        lab(yst)=xst;
        Di=Di(lab,lab);

    end
    
    
end
toc

tic
Eperm1=zeros(A,1);


for i = 1:A %A reputations
    obsnew = randperm(n+m);
    
    Di=D(obsnew,obsnew);
    
    %Dtemp=sum(sum(Di(1:n,(n+1):(n+m))));
    
    Dsumi = sum(sum(Di));
    Dxi = Di(1:n,1:n);%Get distances between original sample
    Dxsumi = sum(sum(Dxi));
    Dyi = Di(n+1:n+m,n+1:n+m);%Get distances between simulation sample
    Dysumi = sum(sum(Dyi));
    Dxysumi = (Dsumi-Dxsumi-Dysumi)/2;
    Eperm1(i) = 2.*Dxysumi/(m.*n)-Dxsumi/(n.^2)-Dysumi/(m.^2);%permutation E stats
end

toc
%Construct permutation distribution and test
%E = sort(Eperm);

reject=Eorigin >prctile(Eperm,100.*(1-alpha));

% if Eorigin > prctile(E,95)
%     reject = 1;
% else
%     reject = 0;
% end
end

