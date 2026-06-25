function [sigmaX sigmaY sigmaXp sigmaYp]=DistribPML(nx,ny,nPML,fac)
% fac is the intensity factor for the PML
% the strength is scaled quadratically (see t.^2 below)
t=linspace(0,1,nPML);

% non-pml region has all zeros
sigmaX=zeros(ny,nx);
sigmaX(:,1:nPML)=repmat(fac*t(end:-1:1).^2,ny,1);
% ny copies of the row vector fac*t(end:-1:1).^2 for each PML layer
% strength increases to the left on the left border
sigmaX(:,nx-nPML+1:nx)=repmat(fac*t.^2,ny,1);
% ny copies of the row vector fac*t.^2 for each PML layer
% strength increases to the right on the right border

sigmaY=zeros(ny,nx);
% strength increases upwards on the top border
sigmaY(1:nPML,:)=repmat(fac*t(end:-1:1)'.^2,1,nx);
% strength increases downwards on the bottom border
sigmaY(ny-nPML+1:ny,:)=repmat(fac*t'.^2,1,nx);


% calculates the derivatives of sigmaX and sigmaY
% exact same as above but scaled by 2*fac*t where the sign depends on the the direction
sigmaXp=zeros(ny,nx);
sigmaXp(:,1:nPML)=repmat(-2*fac*t(end:-1:1),ny,1);
sigmaXp(:,nx-nPML+1:nx)=repmat(2*fac*t,ny,1);

sigmaYp=zeros(ny,nx);
sigmaYp(1:nPML,:)=repmat(-2*fac*t(end:-1:1)',1,nx);
sigmaYp(ny-nPML+1:ny,:)=repmat(2*fac*t',1,nx);

